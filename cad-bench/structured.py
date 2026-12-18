"""Conda-only benchmark for model output expressed as dimensions and a part profile."""

import argparse
import json
import re
from pathlib import Path

import cadquery as cq

from check import build_reference


PROFILES = {
    "plate": "length, width, thickness, hole diameter as hole, end setback as inset",
    "bracket": "foot length as foot, width, thickness, overall height as height, bore diameter as hole, setback below top as inset",
    "flange": "outside diameter as outer, thickness, central bore diameter as bore, bolt hole diameter as bolt, inward rim setback as inset",
    "shaft": "total length as length, lower diameter as major, upper diameter as minor, lower length fraction as ratio",
    "block": "length, width, height, pocket_x, pocket_y, pocket depth as depth",
}
KEYS = {
    "plate": {"length", "width", "thickness", "hole", "inset"},
    "bracket": {"foot", "width", "thickness", "height", "hole", "inset"},
    "flange": {"outer", "thickness", "bore", "bolt", "inset"},
    "shaft": {"length", "major", "minor", "ratio"},
    "block": {"length", "width", "height", "pocket_x", "pocket_y", "depth"},
}


def request_for(case):
    profiles = "\n".join(f"- {family}: {fields}" for family, fields in PROFILES.items())
    return (
        f"{case['prompt']}\n\n"
        'Return one JSON object with exactly "family" and "parameters". Select a profile below '
        "and give every required field as a number. Dimensions are in mm. Fractions run from 0 to 1. "
        "Return only JSON and use the listed field names.\n" + profiles
    )


def single_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def parse_spec(raw):
    raw = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", raw, re.DOTALL)
    spec = json.loads(fence[1] if fence else raw, object_pairs_hook=single_object)
    if not isinstance(spec, dict) or set(spec) != {"family", "parameters"}:
        raise ValueError("expected family and parameters")
    family = spec["family"]
    parameters = spec["parameters"]
    if not isinstance(family, str) or family not in KEYS or not isinstance(parameters, dict):
        raise ValueError("unknown profile or invalid parameters object")
    if set(parameters) != KEYS[family]:
        raise ValueError("unexpected or missing dimension names")
    for key, value in parameters.items():
        # A comparison against finite bounds rejects infinities, NaN and very large integers.
        if type(value) not in (int, float) or not 0 < value <= 10_000:
            raise ValueError(f"invalid dimension: {key}")
    if family == "shaft" and not parameters["ratio"] < 1:
        raise ValueError("shaft ratio must be below one")
    return family, parameters


def render(run):
    from baseline import parse_cases

    cases, digest = parse_cases()
    metadata = json.loads((run / "run.json").read_text())
    if metadata.get("representation") != "fixed-profile-json" or metadata["case_sha256"] != digest:
        raise ValueError("expected a structured run with the frozen cases")
    destination = run / "steps"
    destination.mkdir()
    outcomes = {}
    for case in cases:
        case_id = case["id"]
        if case_id not in metadata["case_ids"]:
            continue
        item = run / case_id
        outcome = outcomes[case_id] = {}
        try:
            details = json.loads((item / "capture.json").read_text())
            if details["inference_error"] or details["finish_reason"] != "stop":
                raise ValueError("incomplete generation")
            family, params = parse_spec((item / "raw.txt").read_text())
        except (OSError, ValueError, RecursionError) as exc:
            outcome["original"] = str(exc)
            continue

        part_dir = destination / case_id
        part_dir.mkdir()
        if case["edit_parameter"] not in params:
            edits = []
            outcome["edits"] = "declared edit dimension absent from selected profile"
        else:
            edits = [(f"edit-{i:02}", {**params, case["edit_parameter"]: value})
                     for i, value in enumerate(case["edits"], 1)]
        for stage, dimensions in [("original", params), *edits]:
            try:
                # Fixed trusted builders receive numbers only. Gold parameters are never passed here.
                solid = build_reference(family, dimensions)
                cq.exporters.export(solid, str(part_dir / f"{stage}.step"))
            except (ValueError, RuntimeError) as exc:
                outcome[stage] = f"{type(exc).__name__}: {exc}"
            else:
                outcome[stage] = "exported"
    (destination / "render.json").write_text(json.dumps(outcomes, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    render(parser.parse_args().run)
