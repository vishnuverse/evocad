"""Generate and score the construction-variant dataset without editing the frozen pilot."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq

from baseline import parse_cases, prepare_edit, request_for
from check import evaluate, stages
from structured import single_object
from variants import HOLDOUT_GROUPS, PROFILES, expectation


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dimensions_for(profile, index):
    """Vary both the editable dimension and other parameters within small authored ranges."""
    values = {}
    for position, (name, value) in enumerate(profile.dimensions.items()):
        if name == profile.edit:
            values[name] = value + 3 * index
        else:
            values[name] = value + (index * (position % 2 + 1) + position) % 5 - 2
    return values


def generate(output):
    _, frozen_hash = parse_cases()
    dataset = {"development": [], "holdout": []}
    manifest = []
    with TemporaryDirectory(prefix="evocad-variants-") as temp:
        step = Path(temp) / "fixture.step"
        for group, profile in PROFILES.items():
            split = "holdout" if group in HOLDOUT_GROUPS else "development"
            count = 2 if split == "holdout" else 10
            for index in range(count):
                params = dimensions_for(profile, index)
                length = params[profile.edit]
                case = {"id": f"{group}-{index + 1:02d}", "family": group.split("_")[0],
                        "group": group, "prompt": profile.description.format(**params),
                        "parameters": params, "edit_parameter": profile.edit,
                        "edits": [length - 8, length + 13]}
                prompt = request_for(case)
                code = profile.program(params)
                checked = {}
                for stage, expected in stages(case):
                    program = code if stage == "original" else prepare_edit(code, profile.edit, expected[profile.edit])
                    # This compiler runs only the authored, fixed templates and generated numeric fixtures.
                    namespace = {}
                    exec(compile(program, case["id"], "exec"), namespace)
                    cq.exporters.export(namespace["result"], str(step))
                    failures = evaluate(step, group, expected, expectation)
                    if failures:
                        raise ValueError(f"{case['id']} {stage}: {failures}")
                    checked[stage] = {"parameters": expected, "step_checks": "passed"}
                dataset[split].append((case, {"instruction": prompt, "response": code}))
                manifest.append({"id": case["id"], "family": case["family"], "group": group, "split": split,
                                 "instruction_sha256": digest(prompt), "response_sha256": digest(code),
                                 "checks": checked})
    assert len({row["instruction_sha256"] for row in manifest}) == len(manifest)
    for group in PROFILES:
        assert len({row["split"] for row in manifest if row["group"] == group}) == 1
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "development.jsonl", [pair for _, pair in dataset["development"]])
    write_json(output / "holdout.json", [case for case, _ in dataset["holdout"]])
    write_rows(output / "holdout-reference.jsonl", [pair for _, pair in dataset["holdout"]])
    holdout_hash = hashlib.sha256((output / "holdout.json").read_bytes()).hexdigest()
    (output / "holdout.sha256").write_text(f"{holdout_hash}  holdout.json\n")
    write_json(output / "manifest.json", {"source": "authored geometry and parameter variants",
        "cadquery": cq.__version__, "frozen_pilot_sha256": frozen_hash, "holdout_sha256": holdout_hash,
        "rows": manifest})
    print(f"Verified {len(manifest)} examples and {3 * len(manifest)} STEP stages.")


def structured_request(case):
    catalog = "\n".join(f"- {name}: {profile.description}" for name, profile in PROFILES.items())
    return (
        f"{case['prompt']}\n\n"
        'Return one JSON object with keys "group" and "parameters". Choose exactly one construction '
        "group from the catalog. For parameters, use the names shown inside braces in its description, "
        "without the braces. Use numeric values in mm. Return only JSON.\n" + catalog
    )


def parse_prediction(raw, case):
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    spec = json.loads(fence[1] if fence else text, object_pairs_hook=single_object)
    if not isinstance(spec, dict) or set(spec) != {"group", "parameters"}:
        raise ValueError("expected group and parameters")
    if spec["group"] != case["group"]:
        raise ValueError("wrong construction group")
    params = spec["parameters"]
    if not isinstance(params, dict) or set(params) != set(PROFILES[case["group"]].dimensions):
        raise ValueError("missing or unexpected dimension names")
    if any(type(value) not in (int, float) or not 0 < value <= 10000 for value in params.values()):
        raise ValueError("invalid numeric dimensions")
    return params


def score(cases_path, run):
    cases, cases_hash = parse_cases(cases_path)
    metadata = json.loads((run / "run.json").read_text())
    if metadata["case_sha256"] != cases_hash:
        raise ValueError("Run used a different benchmark checksum.")
    cases = [case for case in cases if case["id"] in metadata["case_ids"]]
    is_structured = metadata.get("representation") == "variant-json"
    steps = run / "steps"
    if is_structured:
        steps.mkdir()
    elif not steps.is_dir():
        raise ValueError("Run the isolated CadQuery renderer before scoring free-form code.")
    results = {}
    for case in cases:
        case_id = case["id"]
        results[case_id] = outcome = {}
        group = case["group"]
        predicted = None
        if is_structured:
            try:
                details = json.loads((run / case_id / "capture.json").read_text())
                if details["inference_error"] or details["finish_reason"] != "stop":
                    raise ValueError("incomplete generation")
                predicted = parse_prediction((run / case_id / "raw.txt").read_text(), case)
            except (ValueError, OSError, RecursionError) as error:
                outcome.update({stage: [str(error)] for stage, _ in stages(case)})
                continue
            (steps / case_id).mkdir()
        for stage, expected in stages(case):
            path = steps / case_id / f"{stage}.step"
            if is_structured:
                dims = dict(predicted)
                if stage != "original":
                    edit = case["edit_parameter"]
                    dims[edit] = expected[edit]
                try:
                    # Parsed numbers feed our own restricted construction templates.
                    namespace = {}
                    exec(compile(PROFILES[group].program(dims), case_id, "exec"), namespace)
                    cq.exporters.export(namespace["result"], str(path))
                except Exception as error:
                    # Some OCP bindings expose kernel errors directly under Exception.
                    if not isinstance(error, (ValueError, RuntimeError)) and not type(error).__module__.startswith("OCP."):
                        raise
                    outcome[stage] = [f"render_error:{type(error).__name__}:{error}"]
                    continue
            outcome[stage] = evaluate(path, group, expected, expectation)
    report = {"case_sha256": cases_hash, "cases": len(results),
              "original_pass": sum(not result["original"] for result in results.values()),
              "all_stages_pass": sum(not any(result.values()) for result in results.values()),
              "stages_pass": sum(not stage for result in results.values() for stage in result.values()),
              "results": results}
    write_json(run / "score.json", report)
    print({k: v for k, v in report.items() if k != "results"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("generate")
    create.add_argument("--output", type=Path, required=True)
    scoring = sub.add_parser("score")
    scoring.add_argument("--cases", type=Path, required=True)
    scoring.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.output)
    else:
        score(args.cases, args.run)
