"""Scale the authored five-family rows (SPECIFICATION-RULE.md §3-§4). Both sides are known by construction.

Ten construction groups: the five pilot templates and the five development variants. The five holdout variant
groups are never used. Programs are the existing authored templates, so only numbers and wording vary. As in
gen_five_family_pilot.py and diversity.py, only these fixed authored templates with generated numbers are
executed here; no model output is.

    python gen_five_family_scale.py self-check
    python gen_five_family_scale.py generate --output out/five-family-scale-v1
"""

import argparse
import collections
import hashlib
import json
import math
import random
import re
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq

from gen_five_family_pilot import FAMILIES

HERE = Path(__file__).resolve().parent
from baseline import parse_cases, prepare_edit  # noqa: E402  (the pilot module puts cad-bench on sys.path)
from check import evaluate, expected_geometry, stages  # noqa: E402
from contract_v2 import request_for  # noqa: E402
from variants import HOLDOUT_GROUPS, PROFILES, expectation  # noqa: E402

SEED = 20261130
PER_GROUP = 120
VARIANT_GROUPS = ("plate_slot", "bracket_upright_slot", "flange_six_bolts", "shaft_three_steps", "block_pocket_pair")
# One whole construction group is monitoring only, picked by seeded hash among the variant groups.
MONITORING = min(VARIANT_GROUPS, key=lambda g: hashlib.sha256(f"{SEED}:monitoring:{g}".encode()).hexdigest())
FIXED_PERCENT = {"shaft_three_steps": (45, 30, 25)}
RATIOS = (0.25, 0.3, 0.35, 0.375, 0.4, 0.45, 0.5, 0.525, 0.55, 0.6, 0.65, 0.7)

# Three ways to state the frame and stock, three ways to state the features: nine wordings per group.
WORDINGS = {
    "plate": ([
        "Make a flat rectangular plate {length} mm along X, {width} mm along Y and {thickness} mm thick. Put its left end at X=0, centre it on Y=0 and rest its bottom face on Z=0.",
        "I need a rectangular mounting plate. Length runs along X from X=0 and is {length} mm. Width is {width} mm, split equally about Y=0. Thickness is {thickness} mm upward from Z=0.",
        "Create a {thickness} mm plate with a {length} by {width} mm footprint: length on X starting at X=0, width on Y centred on Y=0, underside at Z=0.",
    ], [
        "Add two {hole} mm diameter through-holes along Z on the Y=0 centreline, each hole centre {inset} mm in from its nearest end of the plate.",
        "It has a pair of holes, diameter {hole} mm, going right through the thickness. Both sit on the lengthwise centreline, one near each end, with centres set back {inset} mm from that end.",
        "Drill 2 holes of {hole} mm diameter through Z. Keep both centres on Y=0 and {inset} mm inboard of opposite X ends.",
    ]),
    "bracket": ([
        "Build a square-cornered L bracket from the origin. The foot is {foot} mm along X and {width} mm along Y. The upright stands at the X=0 end, spans the full width and its top is at Z={height} mm. Foot and upright are both {thickness} mm thick, measured into positive X and Z.",
        "Make a right-angle support. Its base leg reaches {foot} mm in +X and is {width} mm wide in +Y, starting at X=Y=Z=0. A full-width wall rises at X=0 to an overall height of {height} mm. Wall thickness and base thickness are {thickness} mm.",
        "I need an L-shaped bracket, {width} mm wide along Y, with a {foot} mm foot along X and an overall height of {height} mm. Its corner sits at the origin with the upright on the X=0 side, and each leg is {thickness} mm thick.",
    ], [
        "Put one {hole} mm diameter hole through the upright along X, centred across the width, with its centre {inset} mm below the top.",
        "The upright has a single through-bore of diameter {hole} mm running in X. Its axis is at mid-width and {inset} mm down from the top edge.",
        "Drill 1 hole, {hole} mm across, through the vertical wall in the X direction: halfway along Y and {inset} mm under the top face.",
    ]),
    "flange": ([
        "Make a round flange of {outer} mm outside diameter and {thickness} mm thickness, on the Z axis with its bottom face at Z=0. It has a {bore} mm diameter through-bore on the axis.",
        "I need a flat disc flange. Outside diameter {outer} mm, thickness {thickness} mm, concentric with Z and starting at Z=0, with a central hole of {bore} mm diameter right through.",
        "Create a ring flange {thickness} mm tall from Z=0, centred on Z: outer diameter {outer} mm and central through-bore diameter {bore} mm.",
    ], [
        "Add four {bolt} mm bolt holes straight through, one each on the +X, +Y, -X and -Y directions, with every hole centre {inset} mm in from the outside edge.",
        "Four through-holes of diameter {bolt} mm lie on the positive and negative X and Y axes. Set each centre {inset} mm inward from the outer rim.",
        "Drill 4 holes, {bolt} mm in diameter, through the thickness at 90 degree spacing starting on +X; keep their centres {inset} mm inside the outer radius.",
    ]),
    "shaft": ([
        "Model a solid two-diameter shaft along Z with its axis through X=Y=0. It starts at Z=0 and its total length is {length} mm.",
        "I need a turned stepped shaft, {length} mm long overall, coaxial with Z and with its lower end face at Z=0.",
        "Create a coaxial stepped pin on the Z axis from Z=0, overall length {length} mm, as one solid.",
    ], [
        "The lower {ratio} percent of the length is {major} mm in diameter and the remaining upper part is {minor} mm in diameter. Leave a square shoulder.",
        "From the bottom, {ratio} percent of the length has diameter {major} mm; everything above has diameter {minor} mm. The step is sharp, with no fillet.",
        "Use a diameter of {major} mm for the first {ratio} percent of the length measured from the bottom, then {minor} mm to the top, joined at a flat shoulder.",
    ]),
    "block": ([
        "Start with a rectangular block {length} mm along X, {width} mm along Y and {height} mm along Z, with its minimum corner at the origin.",
        "I need a machined block occupying positive X, Y and Z from the origin: {length} mm long in X, {width} mm wide in Y, {height} mm tall.",
        "Make rectangular stock with one corner at X=Y=Z=0. Its X size is {length} mm, Y size {width} mm and Z size {height} mm.",
    ], [
        "Cut one rectangular blind pocket into the top face, centred in X and Y, {pocket_x} mm along X, {pocket_y} mm along Y and {depth} mm deep, with square corners.",
        "Mill a single sharp-cornered pocket in the middle of the top: {pocket_x} mm in the X direction by {pocket_y} mm in the Y direction, going {depth} mm down from the top face.",
        "There is 1 centred pocket from the top, with sides parallel to X and Y. It measures {pocket_x} mm (X) by {pocket_y} mm (Y) and its depth is {depth} mm. The corners stay square.",
    ]),
    "plate_slot": ([
        "Make a rectangular plate {length} mm along X, {width} mm along Y and {thickness} mm thick, from the origin into positive X, Y and Z.",
        "I need a flat plate with one corner at the origin: length {length} mm on X, width {width} mm on Y, thickness {thickness} mm on Z.",
        "Create a {thickness} mm thick plate whose footprint runs {length} mm in +X and {width} mm in +Y from X=Y=0, with its underside at Z=0.",
    ], [
        "Cut one rounded-end slot right through the thickness, centred on the plate, long axis along X, {slot_length} mm long overall including the round ends and {slot_width} mm wide.",
        "A single through-slot with semicircular ends sits at the middle of the plate and points along X. Overall slot length is {slot_length} mm and slot width is {slot_width} mm.",
        "Through the centre of the plate, mill 1 capsule-shaped opening aligned with X: {slot_width} mm across and {slot_length} mm from tip to tip.",
    ]),
    "bracket_upright_slot": ([
        "Build a square L bracket from the origin. The foot is {foot} mm along X and {width} mm along Y. The upright at X=0 spans the full width and reaches Z={height} mm. Both legs are {thickness} mm thick, into positive axes.",
        "I need a right-angle bracket with its corner at the origin: a {foot} mm foot in +X, a width of {width} mm in +Y, an upright on the X=0 side with overall height {height} mm, and {thickness} mm leg thickness.",
        "Make an L-shaped support {width} mm wide. Its horizontal leg extends {foot} mm along X from X=0; its vertical leg at that end is {height} mm tall overall. Each leg is {thickness} mm thick.",
    ], [
        "Cut one rounded-end slot through the upright's thickness, with its long axis horizontal along Y, {slot_length} mm long overall and {slot_width} mm wide. Centre it across the width, with its centreline {inset} mm below the top.",
        "The upright has a single horizontal through-slot with semicircular ends: overall length {slot_length} mm along Y, width {slot_width} mm, centred at mid-width and {inset} mm down from the top face.",
        "Through the vertical leg, in the X direction, cut 1 capsule opening that runs along Y. It is {slot_length} mm tip to tip and {slot_width} mm high; its centre is halfway across the width and {inset} mm under the top.",
    ]),
    "flange_six_bolts": ([
        "Make a round flange of {outer} mm outside diameter and {thickness} mm thickness, on the Z axis from Z=0, with a {bore} mm diameter through-bore on the axis.",
        "I need a disc flange centred on Z with its bottom at Z=0: outside diameter {outer} mm, thickness {thickness} mm, central through-hole diameter {bore} mm.",
        "Create a ring flange {thickness} mm tall, concentric with Z and starting at Z=0. Its outer diameter is {outer} mm and its bore is {bore} mm, right through.",
    ], [
        "Add six {hole} mm through-holes equally spaced around the axis, the first on +X, with every hole centre {inset} mm in from the outside edge.",
        "Six bolt holes of diameter {hole} mm go through the thickness. Space them evenly in a circle starting on the +X direction, each centre set {inset} mm inward from the outer rim.",
        "Drill 6 holes, {hole} mm in diameter, through Z at equal angles beginning at +X; keep their centres {inset} mm inside the outer radius.",
    ]),
    "shaft_three_steps": ([
        "Turn a solid coaxial shaft on the Z axis, starting at Z=0, with an overall length of {length} mm and three diameters.",
        "I need a three-step shaft centred on Z with its lower end at Z=0 and a total length of {length} mm, as one solid.",
        "Model a stepped shaft, {length} mm long overall, along Z from Z=0 with its axis at X=Y=0. It has three sections.",
    ], [
        "From the bottom, the first 45 percent of the length has diameter {major} mm, the next 30 percent has diameter {middle} mm and the last 25 percent has diameter {minor} mm. Leave square shoulders.",
        "Section lengths as fractions of the total, bottom to top: 45 percent at {major} mm diameter, then 30 percent at {middle} mm, then 25 percent at {minor} mm. Both steps are sharp.",
        "The diameters are {major} mm for the lowest 45 percent, {middle} mm for the following 30 percent and {minor} mm for the top 25 percent of the length, with flat shoulders.",
    ]),
    "block_pocket_pair": ([
        "Start with a rectangular block {length} mm along X, {width} mm along Y and {height} mm along Z, with its minimum corner at the origin.",
        "I need a machined block in positive X, Y and Z from the origin, {length} mm long in X, {width} mm wide in Y and {height} mm tall.",
        "Make rectangular stock with one corner at X=Y=Z=0: X size {length} mm, Y size {width} mm, Z size {height} mm.",
    ], [
        "Cut two identical blind pockets into the top face, each {pocket_x} mm along X, {pocket_y} mm along Y and {depth} mm deep with square corners. Centre both across the width, with their centres at one quarter and three quarters of the block length along X.",
        "Mill a pair of sharp-cornered pockets from the top. Each is {pocket_x} mm in X by {pocket_y} mm in Y, {depth} mm deep, and centred in Y. Along X their centres sit a quarter and three quarters of the way along the block.",
        "There are 2 matching rectangular pockets in the top: {pocket_x} mm (X) by {pocket_y} mm (Y), depth {depth} mm, square corners, both on the mid-width line, positioned at one quarter and at three quarters of the length.",
    ]),
}

EDITABLE = {**{f: spec[1] for f, spec in FAMILIES.items()}, **{g: PROFILES[g].edit for g in VARIANT_GROUPS}}


def draw(rng, low, high, step=1.0):
    value = low + step * rng.randint(0, int((high - low) / step))
    return int(value) if float(value).is_integer() else round(value, 3)


def sample(group, rng):
    """Random dimensions; validity is decided separately by `valid` for all three stages."""
    d = lambda a, b, step=1.0: draw(rng, a, b, step)
    t = d(3, 14)
    if group == "plate":
        return dict(length=d(50, 180), width=d(24, 80), thickness=t, hole=d(3, 12, .5), inset=d(5, 24, .5))
    if group == "bracket":
        return dict(foot=d(28, 100), width=d(20, 64), thickness=d(3, 10), height=d(30, 90), hole=d(4, 14, .5), inset=d(6, 20, .5))
    if group == "flange":
        return dict(outer=d(50, 150), thickness=t, bore=d(10, 50), bolt=d(3.5, 11, .5), inset=d(5, 20, .5))
    if group == "shaft":
        return dict(length=d(45, 180), major=d(16, 48), minor=d(8, 36), ratio=rng.choice(RATIOS))
    if group == "block":
        return dict(length=d(45, 150), width=d(28, 80), height=d(10, 36), pocket_x=d(10, 60), pocket_y=d(8, 44), depth=d(2.5, 20, .5))
    if group == "plate_slot":
        return dict(length=d(55, 170), width=d(28, 80), thickness=t, slot_length=d(16, 70), slot_width=d(5, 18, .5))
    if group == "bracket_upright_slot":
        return dict(foot=d(30, 100), width=d(28, 70), thickness=d(3, 10), height=d(34, 90), slot_length=d(12, 44), slot_width=d(4, 12, .5), inset=d(6, 22, .5))
    if group == "flange_six_bolts":
        return dict(outer=d(60, 160), thickness=t, bore=d(10, 50), hole=d(3.5, 11, .5), inset=d(5, 20, .5))
    if group == "shaft_three_steps":
        return dict(length=d(60, 180), major=d(24, 52), middle=d(16, 40), minor=d(8, 30))
    return dict(length=d(70, 170), width=d(28, 80), height=d(10, 36), pocket_x=d(10, 50), pocket_y=d(8, 44), depth=d(2.5, 20, .5))


def valid(group, p):
    """Features stay apart from each other and from faces by at least 2 mm."""
    g = 2
    if group == "plate":
        return p["inset"] >= p["hole"] / 2 + g and p["width"] >= p["hole"] + 2 * g and p["length"] - 2 * p["inset"] >= p["hole"] + g
    if group == "bracket":
        return (p["inset"] >= p["hole"] / 2 + g and p["height"] - p["inset"] - p["hole"] / 2 >= p["thickness"] + g
                and p["width"] >= p["hole"] + 2 * g and p["foot"] >= p["thickness"] + 12
                # check.py probes for upright material at width/4, so it can only judge holes that stay clear of it
                and p["width"] / 4 >= p["hole"] / 2 + 0.5)
    if group in ("flange", "flange_six_bolts"):
        hole = p["bolt"] if group == "flange" else p["hole"]
        radius = p["outer"] / 2 - p["inset"]
        chord = radius * (math.sqrt(2) if group == "flange" else 1)
        return p["inset"] >= hole / 2 + g and radius - hole / 2 >= p["bore"] / 2 + g and chord >= hole + g
    if group == "shaft":
        return p["major"] - p["minor"] >= 3 and p["length"] * min(p["ratio"], 1 - p["ratio"]) >= 6
    if group == "block":
        return p["pocket_x"] <= p["length"] - 3 * g and p["pocket_y"] <= p["width"] - 3 * g and p["depth"] <= p["height"] - g
    if group == "plate_slot":
        return p["slot_length"] >= p["slot_width"] + 6 and p["slot_length"] <= p["length"] - 3 * g and p["slot_width"] <= p["width"] - 3 * g
    if group == "bracket_upright_slot":
        return (p["slot_length"] >= p["slot_width"] + 4 and p["slot_length"] <= p["width"] - 3 * g
                and p["inset"] >= p["slot_width"] / 2 + g and p["height"] - p["inset"] - p["slot_width"] / 2 >= p["thickness"] + g
                and p["foot"] >= p["thickness"] + 12)
    if group == "shaft_three_steps":
        return p["major"] - p["middle"] >= 3 and p["middle"] - p["minor"] >= 3
    return (p["length"] / 2 - p["pocket_x"] >= 2 * g and p["pocket_y"] <= p["width"] - 3 * g and p["depth"] <= p["height"] - g)


def program(group, p):
    if group in FAMILIES:
        assignments = "\n".join(f"{name} = {value!r}" for name, value in p.items())
        return f"import cadquery as cq\n\n{assignments}\n\n{FAMILIES[group][3]}"
    return PROFILES[group].program(p)


def checker(group):
    return expected_geometry if group in FAMILIES else expectation


def percentages(group, p):
    return list(FIXED_PERCENT.get(group, ())) + ([p["ratio"] * 100] if "ratio" in p else [])


def describe(group, frame, feature, p):
    shown = {k: f"{v * 100:g}" if k == "ratio" else f"{v:g}" for k, v in p.items()}
    return f"{WORDINGS[group][0][frame]} {WORDINGS[group][1][feature]}".format(**shown)


def lint(text, p, extra_percent=()):
    """SPEC-RULE-v1 number check. Returns problems; empty means none found."""
    numbers = [float(n) for n in re.findall(r"(?<![A-Za-z_\d.])\d+(?:\.\d+)?", text)]
    declared = collections.Counter(round(float(v * 100 if k == "ratio" else v), 6) for k, v in p.items())
    percent = {round(float(x), 6) for x in extra_percent}
    counted = collections.Counter(numbers)
    problems = [f"undeclared number {n:g}" for n in sorted(set(numbers))
                if n not in declared and n != 0 and n not in percent and not is_count(text, n)]
    problems += [f"declared {v:g} stated {counted[v]} of {c}" for v, c in declared.items() if counted[v] < c]
    problems += [f"code token {t}" for t in re.findall(r"\w+_\w+|\bcq\b|\w\(|\bimport\b|\bWorkplane\b", text)]
    return problems


def is_count(text, number):
    """Counts and the 90 degree spacing used by some wordings."""
    return bool(re.search(rf"(?<![\d.]){number:g}(?![\d.])\s+(?:holes?|centred pocket|matching rectangular pockets|capsule opening|capsule-shaped opening|degree)", text))


def held_out():
    """Parameter tuples and solids that must not appear: benchmark, variant holdout, and earlier authored rows."""
    tuples, solids = set(), []
    frozen, frozen_hash = parse_cases()
    holdout = json.loads((HERE / "out" / "five-family-variants-v1" / "holdout.json").read_text())
    for cases, expect, key in ((frozen, expected_geometry, "family"), (holdout, expectation, "group")):
        for case in cases:
            for _, params in stages(case):
                tuples.add(tuple(sorted(params.items())))
                bounds, volume, _ = expect(case[key], params)
                solids.append((sorted(bounds[i + 1] - bounds[i] for i in (0, 2, 4)), volume))
    assert len(solids) == 60
    return tuples, solids, frozen_hash


def same_solid(bounds, volume, solids):
    extents = sorted(bounds[i + 1] - bounds[i] for i in (0, 2, 4))
    return any(math.isclose(volume, v, rel_tol=1e-4) and all(abs(a - b) <= 0.01 for a, b in zip(extents, box))
               for box, v in solids)


def build_cases(group, tuples, solids, count, step):
    """Yield verified (params, edits, instruction, code, wording) until `count` rows exist."""
    rng = random.Random(f"{SEED}:{group}")
    editable, seen, made, rejected = EDITABLE[group], set(), 0, collections.Counter()
    while made < count:
        rejected["draws"] += 1
        assert rejected["draws"] < 200000, f"{group}: cannot sample enough valid rows ({made})"
        p = sample(group, rng)
        edits = [p[editable] - rng.randint(4, 12), p[editable] + rng.randint(6, 18)]
        case = {"family": group.split("_")[0], "group": group, "parameters": p, "edit_parameter": editable, "edits": edits}
        all_stages = list(stages(case))
        if not all(valid(group, params) for _, params in all_stages):
            rejected["invalid_dimensions"] += 1
            continue
        key = tuple(sorted(p.items()))
        if key in seen or any(tuple(sorted(params.items())) in tuples for _, params in all_stages):
            rejected["duplicate_or_held_out_dimensions"] += 1
            continue
        if any(same_solid(*checker(group)(group, params)[:2], solids) for _, params in all_stages):
            rejected["same_size_and_volume_as_held_out_solid"] += 1
            continue
        frame, feature = divmod(made % 9, 3)
        text = describe(group, frame, feature, p)
        problems = lint(text, p, FIXED_PERCENT.get(group, ()))
        assert not problems, (group, frame, feature, p, problems)
        code = program(group, p)
        for stage, expected in all_stages:
            source = code if stage == "original" else prepare_edit(code, editable, expected[editable])
            scope = {}
            exec(compile(source, group, "exec"), scope)  # authored template plus generated numbers only
            cq.exporters.export(scope["result"], str(step))
            failures = evaluate(step, group, expected, checker(group))
            assert not failures, (group, stage, expected, failures)  # a failure is a bug to look at, never skipped
        seen.add(key)
        made += 1
        yield p, edits, request_for(dict(case, prompt=text)), code, f"{frame}{feature}", rejected


def generate(output):
    assert not set(WORDINGS) & HOLDOUT_GROUPS and len(WORDINGS) == 10 and MONITORING in VARIANT_GROUPS
    tuples, solids, frozen_hash = held_out()
    # Earlier authored rows are not reused: collect their prompts and programs to rule out copies.
    earlier = [json.loads(line) for name in ("five-family-pilot-v1", "five-family-variants-v1")
               for path in sorted((HERE / "out" / name).glob("*.jsonl")) for line in path.read_text().splitlines() if line.strip()]
    assert len(earlier) == 80, len(earlier)
    rows, manifest, rejections = {"train": [], "monitoring": []}, [], {}
    with TemporaryDirectory(prefix="evocad-scale-") as temp:
        step = Path(temp) / "fixture.step"
        for group in WORDINGS:
            split = "monitoring" if group == MONITORING else "train"
            for index, (p, edits, instruction, code, wording, rejected) in enumerate(
                    build_cases(group, tuples, solids, PER_GROUP, step), 1):
                rows[split].append({"instruction": instruction, "response": code})
                manifest.append({"id": f"scale-{group}-{index:03d}", "group": group, "family": group.split("_")[0],
                                 "split": split, "wording": wording, "parameters": p, "edit_parameter": EDITABLE[group],
                                 "edits_verified": edits, "instruction_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
                                 "response_sha256": hashlib.sha256(code.encode()).hexdigest()})
            rejections[group] = dict(rejected)
            print(group, split, PER_GROUP, "rows verified", flush=True)
    every = rows["train"] + rows["monitoring"]
    assert len({r["instruction"] for r in every}) == len(every) == len({r["response"] for r in every})
    assert not {r["response"] for r in every} & {r["response"] for r in earlier}
    for group in WORDINGS:
        assert len({m["split"] for m in manifest if m["group"] == group}) == 1
    output.mkdir(parents=True, exist_ok=False)
    for split, data in rows.items():
        (output / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data))
    (output / "manifest.json").write_text(json.dumps({
        "source": "locally authored templates; instruction and program known by construction", "seed": SEED,
        "cadquery": version("cadquery"), "contract": "contract_v2.request_for", "benchmark_sha256": frozen_hash,
        "counts": {s: len(d) for s, d in rows.items()}, "construction_groups": len(WORDINGS),
        "monitoring_group": MONITORING, "excluded_holdout_groups": sorted(HOLDOUT_GROUPS),
        "wordings_per_group": 9, "stages_verified": 3 * len(every), "sampling_rejections": rejections,
        "limitations": "Numbers vary within ten constructions with nine wordings each. The five train/benchmark "
                       "family constructions are the same constructions the benchmark tests. Wordings have one author.",
        "rows": manifest}, indent=1) + "\n")
    print({s: len(d) for s, d in rows.items()}, "monitoring group:", MONITORING)


def self_check():
    """Rule calibration on the ten gold prompts, lint negatives, and two rows per group through the real checks."""
    frozen, _ = parse_cases()
    gold = {c["id"]: lint(c["prompt"], c["parameters"]) for c in frozen}
    print("gold prompts with lint findings:", {k: v for k, v in gold.items() if v} or "none")
    p = dict(length=104, width=42, thickness=6, hole=8, inset=13)
    assert any("undeclared number 91" in x for x in lint("104 42 6 8 13, holes at X = 13 and X = 91", p))
    assert any("declared 13" in x for x in lint("104 by 42 by 6 with 8 mm holes", p))
    assert any("code token" in x for x in lint("104 42 6 8 13 cq.Workplane('XY')", p))
    for group in WORDINGS:
        rng = random.Random(1)
        while True:
            candidate = sample(group, rng)
            if valid(group, candidate):
                break
        if group == "shaft":  # every ratio must survive the percent round trip
            for ratio in RATIOS:
                q = dict(candidate, ratio=ratio)
                assert not lint(describe(group, 0, 0, q), q), (ratio, lint(describe(group, 0, 0, q), q))
        for frame in range(3):
            for feature in range(3):
                text = describe(group, frame, feature, candidate)
                assert not lint(text, candidate, FIXED_PERCENT.get(group, ())), (group, frame, feature, lint(text, candidate), text)
    tuples, solids, _ = held_out()
    with TemporaryDirectory() as temp:
        for group in WORDINGS:
            assert len(list(build_cases(group, tuples, solids, 2, Path(temp) / "s.step"))) == 2
    # The geometry check must reject a program that does not match its dimensions.
    with TemporaryDirectory() as temp:
        step = Path(temp) / "s.step"
        scope = {}
        exec(compile(program("plate", p), "negative", "exec"), scope)
        cq.exporters.export(scope["result"], str(step))
        assert evaluate(step, "plate", dict(p, inset=15))
    print("self-check passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("self-check")
    sub.add_parser("generate").add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.output)
    else:
        self_check()
