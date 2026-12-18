"""Build a small SFT pilot from authored CAD templates and verify its STEP edits."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq

BENCH = Path(__file__).resolve().parent.parent / "cad-bench"
sys.path.insert(0, str(BENCH))
from baseline import parse_cases, prepare_edit, request_for
from check import evaluate, stages


FAMILIES = {
    "plate": (
        "length width thickness hole inset", "length",
        "A {thickness} mm thick mounting plate spans X=0 to X={length} mm. Make it {width} mm wide, centered on Y=0, with its underside at Z=0. Put Ø{hole} mm through-holes on the centerline, {inset} mm in from either end.",
        """stock = cq.Workplane("XY").box(length, width, thickness, centered=(False, True, False))
cutter = cq.Workplane("XY").pushPoints([(inset, 0), (length - inset, 0)]).circle(hole / 2).extrude(thickness)
result = stock.cut(cutter)
""",
        [(118, 52, 7, 10, 16), (69, 31, 3, 4, 8), (142, 63, 9, 11, 19), (87, 35, 5, 6.5, 11.5)],
    ),
    "bracket": (
        "foot width thickness height hole inset", "height",
        "The foot of a square L support extends {foot} mm along X and {width} mm along Y from the origin. Its upright is at X=0, spans the full Y width, and reaches Z={height} mm. Both walls are {thickness} mm thick in the positive directions. Bore Ø{hole} mm along X through the upright at mid-width, {inset} mm below the top.",
        """foot_solid = cq.Workplane("XY").box(foot, width, thickness, centered=False)
upright = cq.Workplane("XY").box(thickness, width, height, centered=False)
bore = cq.Workplane("YZ", origin=(0, width / 2, height - inset)).circle(hole / 2).extrude(thickness)
result = foot_solid.union(upright).cut(bore)
""",
        [(65, 39, 7, 58, 9, 12), (32, 22, 4, 31, 5, 7), (83, 48, 8, 72, 12, 16), (47, 28, 5, 42, 6.5, 10.5)],
    ),
    "flange": (
        "outer thickness bore bolt inset", "outer",
        "Make a Ø{outer} mm ring flange {thickness} mm tall, centered on Z and starting at Z=0. The axial bore is Ø{bore} mm. Put a Ø{bolt} mm through-hole on each signed X and Y axis. Locate each hole center {inset} mm inward from the outside edge.",
        """radius = outer / 2
bolt_radius = radius - inset
ring = cq.Workplane("XY").circle(radius).circle(bore / 2).extrude(thickness)
points = [(bolt_radius, 0), (-bolt_radius, 0), (0, bolt_radius), (0, -bolt_radius)]
cutters = cq.Workplane("XY").pushPoints(points).circle(bolt / 2).extrude(thickness)
result = ring.cut(cutters)
""",
        [(109, 13, 32, 8, 13), (58, 6, 18, 4, 7), (126, 15, 39, 9, 15), (79, 9, 24, 5.5, 9.5)],
    ),
    "shaft": (
        "length major minor ratio", "length",
        "Turn a two-diameter shaft along Z, starting at the origin and ending at Z={length} mm. The lower {ratio} percent is Ø{major} mm and the rest is Ø{minor} mm. Keep a square shoulder and join the sections into a solid.",
        """shoulder_z = length * ratio
lower = cq.Workplane("XY").circle(major / 2).extrude(shoulder_z)
upper = cq.Workplane("XY", origin=(0, 0, shoulder_z)).circle(minor / 2).extrude(length - shoulder_z)
result = lower.union(upper)
""",
        [(112, 31, 17, 0.45), (57, 18, 11, 0.25), (138, 39, 25, 0.65), (77, 23, 14, 0.525)],
    ),
    "block": (
        "length width height pocket_x pocket_y depth", "length",
        "Machine a {length} mm X by {width} mm Y by {height} mm Z block from the origin in positive directions. Cut a centered {pocket_x} mm by {pocket_y} mm rectangular pocket aligned to X and Y. It is {depth} mm deep from the top and has square corners.",
        """stock = cq.Workplane("XY").box(length, width, height, centered=False)
pocket = cq.Workplane("XY", origin=(length / 2, width / 2, height - depth))
pocket = pocket.rect(pocket_x, pocket_y).extrude(depth)
result = stock.cut(pocket)
""",
        [(97, 55, 22, 31, 21, 7), (48, 29, 12, 16, 11, 3.5), (116, 65, 27, 42, 26, 9), (74, 40, 17, 24, 13, 5.5)],
    ),
}


def generate(output):
    frozen, frozen_hash = parse_cases()
    held_out = {(case["family"], tuple(sorted(params.items())))
                for case in frozen for _, params in stages(case)}
    prompt_hashes = {hashlib.sha256(request_for(case).encode()).hexdigest() for case in frozen}
    rows = []
    manifest = []
    with TemporaryDirectory() as temp_dir:
        step = Path(temp_dir) / "fixture.step"
        for family, (names, editable, description, body, examples) in FAMILIES.items():
            for index, values in enumerate(examples, 1):
                params = dict(zip(names.split(), values, strict=True))
                wording = dict(params)
                if family == "shaft":
                    wording["ratio"] = f"{params['ratio'] * 100:g}"
                edits = [params[editable] - 6, params[editable] + 11]
                case_id = f"sft-{family}-{index:02d}"
                case = {"family": family, "parameters": params, "edit_parameter": editable, "edits": edits,
                        "prompt": description.format(**wording)}
                prompt = request_for(case)
                prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
                if prompt_hash in prompt_hashes:
                    raise ValueError(f"Duplicate prompt: {case_id}")
                prompt_hashes.add(prompt_hash)
                assignments = "\n".join(f"{name} = {value!r}" for name, value in params.items())
                code = f"import cadquery as cq\n\n{assignments}\n\n{body}"
                checks = {}
                for stage, expected in stages(case):
                    if (family, tuple(sorted(expected.items()))) in held_out:
                        raise ValueError(f"Duplicate held-out dimensions: {case_id} {stage}")
                    source = code if stage == "original" else prepare_edit(code, editable, expected[editable])
                    # Inputs are authored templates and numeric fixtures declared in this module.
                    scope = {}
                    exec(compile(source, case_id, "exec"), scope)
                    cq.exporters.export(scope["result"], str(step))
                    failures = evaluate(step, family, expected)
                    if failures:
                        raise ValueError(f"{case_id} {stage} failed: {failures}")
                    checks[stage] = {"parameters": expected, "step_checks": "passed"}
                rows.append({"instruction": prompt, "response": code})
                manifest.append({"id": case_id, "family": family, "construction_group": f"authored-{family}-v1",
                                 "instruction_sha256": prompt_hash,
                                 "response_sha256": hashlib.sha256(code.encode()).hexdigest(), "checks": checks})

    output.mkdir(parents=True, exist_ok=False)
    (output / "train.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    (output / "manifest.json").write_text(json.dumps({"source": "locally authored synthetic pilot",
        "cadquery": cq.__version__, "benchmark_sha256": frozen_hash, "rows": manifest}, indent=2) + "\n")
    print(f"Verified {len(rows)} training pairs across {len(FAMILIES)} construction groups.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    generate(parser.parse_args().output)
