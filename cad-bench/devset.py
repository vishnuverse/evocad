"""Development test set: the cases that may be looked at and tuned against, so the 20 held-out cases need not be.

Two tiers, 30 cases, two edits each:
- seen: the 9 constructions that were uploaded for training, with new dimensions and a new wording each;
- unseen: shaft_three_steps (kept out of the upload as the monitoring group) and 5 constructions written here.
No holdout construction is used. Same contract (contract_v2) and renderer as the benchmark.

    python devset.py build                         write dev/cases_dev.json (refuses to overwrite)
    python devset.py verify --run DIR              render reference programs and wrong-part controls in Docker
    python devset.py score --run DIR               score a captured model run prepared and rendered with baseline.py
"""

import argparse
import collections
import contextlib
import hashlib
import io
import json
import math
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "cad-train-data"))

import gen_five_family_scale as scale
from baseline import parse_cases, prepare_edit, render
from check import evaluate, expected_geometry, stages, void_probes
from contract_v2 import request_for
from variants import HOLDOUT_GROUPS, expectation as variant_expectation, rectangular_probes

CASES = HERE / "dev" / "cases_dev.json"
SEED = "20261201:dev"
PER_GROUP = {"seen": 2, "unseen": 2}
SEEN = tuple(g for g in scale.WORDINGS if g != scale.MONITORING)
NEW = ("plate_corner_holes", "bracket_twin_holes", "flange_raised_hub", "shaft_mid_collar", "block_end_step")
UNSEEN = (scale.MONITORING, *NEW)

# One wording per construction, none of them among the nine training wordings.
SEEN_WORDINGS = {
    "plate": "Please model a mounting plate. It lies in positive X from the origin end X=0, is {length} mm long, {width} mm wide about the Y=0 centre plane and {thickness} mm thick above Z=0. Two holes, each {hole} mm across, pass vertically through it on the middle line, {inset} mm from the two short ends respectively.",
    "bracket": "Design an angle bracket that begins at the origin. All of the part lies in the positive X, Y and Z directions from the origin. Its flat leg is {foot} mm in the X direction, its width in Y is {width} mm, and the wall rising at X=0 finishes {height} mm above Z=0. Each leg has a {thickness} mm section. Through that wall, along X, goes a {hole} mm hole on the width centre, its axis {inset} mm beneath the top of the wall.",
    "flange": "A circular flange is wanted, axis along Z, seated on Z=0: {thickness} mm thick, {outer} mm across, with a {bore} mm centre bore passing through. Around it are four {bolt} mm through-holes on the X and Y axes, one in each direction, each axis {inset} mm in from the rim.",
    "shaft": "I want a one-piece pin with two diameters, axis on Z, base at Z=0, {length} mm tall in total. The bottom {ratio} percent of that height measures {major} mm across; the rest above the sharp step measures {minor} mm across.",
    "block": "Please make a cuboid from the origin, {length} mm in X, {width} mm in Y and {height} mm in Z. All of the part lies in the positive X, Y and Z directions from the origin. In the middle of its top, sink one flat-bottomed rectangular recess {depth} mm deep that measures {pocket_x} mm along X and {pocket_y} mm along Y, with sharp corners.",
    "plate_slot": "A flat plate is needed with its lower corner at the origin, {length} mm along X by {width} mm along Y, {thickness} mm thick. Open a single obround slot through it at its middle, running lengthwise in X; end to end it is {slot_length} mm and across it is {slot_width} mm.",
    "bracket_upright_slot": "Design an angle support from the origin. All of the part lies in the positive X, Y and Z directions from the origin. It has a {foot} mm base leg in X, {width} mm width in Y, a wall at X=0 reaching Z={height} mm, and {thickness} mm material in both legs. Pierce the wall with one sideways obround slot that runs in Y, {slot_length} mm end to end and {slot_width} mm across, on the width centre, with its middle {inset} mm beneath the wall top.",
    "flange_six_bolts": "A circular flange is wanted on the Z axis, seated on Z=0: {thickness} mm thick, {outer} mm across, with a {bore} mm bore through its centre. Put six {hole} mm through-holes on one bolt circle, evenly spaced with one on the +X axis, each axis {inset} mm in from the rim.",
    "block_pocket_pair": "Please make a cuboid from the origin, {length} mm in X, {width} mm in Y and {height} mm in Z. All of the part lies in the positive X, Y and Z directions from the origin. Then sink two equal sharp-cornered recesses into its top, each {pocket_x} mm along X by {pocket_y} mm along Y and {depth} mm deep. Both sit midway across Y; along X their middles are a quarter and three quarters of the way from the origin end.",
    "shaft_three_steps": "I want a one-piece stepped pin, axis on Z, base at Z=0, {length} mm tall. Going upward, it measures {major} mm across for 45 percent of the height, then {middle} mm across for 30 percent, then {minor} mm across for the final 25 percent, with sharp steps.",
    "plate_corner_holes": "Make a rectangular plate from the origin into positive axes, {length} mm along X, {width} mm along Y and {thickness} mm thick. Drill four {hole} mm through-holes, one near each corner, each centre {inset} mm in from both of the nearest edges.",
    "bracket_twin_holes": "Build a square L bracket from the origin: the foot is {foot} mm along X and {width} mm along Y, the upright at X=0 reaches Z={height} mm, and both legs are {thickness} mm thick. All of the part lies in the positive X, Y and Z directions from the origin. Drill two {hole} mm holes through the upright along X. Both centres are {inset} mm below the top, and each is {side} mm in from its nearest side face in Y.",
    "flange_raised_hub": "Make a flange on the Z axis with its bottom at Z=0. The disc is {outer} mm in diameter and {thickness} mm thick. A concentric round hub {hub} mm in diameter rises a further {hub_height} mm from the top of the disc. A {bore} mm bore goes through the hub and the disc.",
    "shaft_mid_collar": "Turn a solid shaft on the Z axis from Z=0, {length} mm long and {diameter} mm in diameter, with one square-shouldered collar {collar} mm in diameter and {collar_width} mm wide along Z, centred at half the shaft length.",
    "block_end_step": "Start with a block from the origin, {length} mm along X, {width} mm along Y and {height} mm along Z. All of the part lies in the positive X, Y and Z directions from the origin. Cut a square step into the top at the far X end, across the full width: it extends {step_length} mm back from that end and {step_depth} mm down from the top.",
}
NEW_PROGRAMS = {
    "plate_corner_holes": '''stock = cq.Workplane("XY").box(length, width, thickness, centered=False)
points = [(x, y) for x in (inset, length - inset) for y in (inset, width - inset)]
result = stock.cut(cq.Workplane("XY").pushPoints(points).circle(hole / 2).extrude(thickness))
''',
    "bracket_twin_holes": '''base = cq.Workplane("XY").box(foot, width, thickness, centered=False)
upright = cq.Workplane("XY").box(thickness, width, height, centered=False)
plane = cq.Workplane("YZ")
cutters = plane.pushPoints([(side, height - inset), (width - side, height - inset)]).circle(hole / 2).extrude(thickness)
result = base.union(upright).cut(cutters)
''',
    "flange_raised_hub": '''disc = cq.Workplane("XY").circle(outer / 2).extrude(thickness)
boss = cq.Workplane("XY", origin=(0, 0, thickness)).circle(hub / 2).extrude(hub_height)
cutter = cq.Workplane("XY").circle(bore / 2).extrude(thickness + hub_height)
result = disc.union(boss).cut(cutter)
''',
    "shaft_mid_collar": '''core = cq.Workplane("XY").circle(diameter / 2).extrude(length)
ring = cq.Workplane("XY", origin=(0, 0, length / 2 - collar_width / 2)).circle(collar / 2).extrude(collar_width)
result = core.union(ring)
''',
    "block_end_step": '''stock = cq.Workplane("XY").box(length, width, height, centered=False)
step = cq.Workplane("XY", origin=(length - step_length, 0, height - step_depth))
result = stock.cut(step.box(step_length, width, step_depth, centered=False))
''',
}
# For each new construction: a program that ignores the dependency on the edited size (must be rejected).
STALE = {"plate_corner_holes": ("length - inset", "{length} - inset"), "bracket_twin_holes": ("height - inset", "{height} - inset"),
         "flange_raised_hub": ("circle(outer / 2)", "circle({outer} / 2)"), "shaft_mid_collar": ("length / 2 - collar_width / 2", "{length} / 2 - collar_width / 2"),
         "block_end_step": ("length - step_length, 0", "{length} - step_length, 0")}
NEW_EDIT = {"plate_corner_holes": "length", "bracket_twin_holes": "height", "flange_raised_hub": "outer",
            "shaft_mid_collar": "length", "block_end_step": "length"}


def sample(group, rng):
    if group not in NEW:
        return scale.sample(group, rng)
    d = lambda a, b, step=1.0: scale.draw(rng, a, b, step)
    if group == "plate_corner_holes":
        return dict(length=d(60, 160), width=d(36, 90), thickness=d(3, 14), hole=d(3, 10, .5), inset=d(6, 16, .5))
    if group == "bracket_twin_holes":
        return dict(foot=d(30, 90), width=d(36, 80), thickness=d(3, 10), height=d(34, 90), hole=d(4, 10, .5), inset=d(7, 18, .5), side=d(7, 16, .5))
    if group == "flange_raised_hub":
        return dict(outer=d(70, 150), thickness=d(4, 14), hub=d(24, 60), hub_height=d(4, 20), bore=d(8, 30))
    if group == "shaft_mid_collar":
        return dict(length=d(60, 180), diameter=d(10, 30), collar=d(18, 52), collar_width=d(4, 20))
    return dict(length=d(60, 150), width=d(24, 70), height=d(12, 40), step_length=d(8, 40), step_depth=d(3, 20, .5))


def valid(group, p):
    if group not in NEW:
        return scale.valid(group, p)
    if group == "plate_corner_holes":
        return (p["inset"] >= p["hole"] / 2 + 2 and p["length"] - 2 * p["inset"] >= p["hole"] + 4
                and p["width"] - 2 * p["inset"] >= p["hole"] + 4)
    if group == "bracket_twin_holes":
        return (p["side"] >= p["hole"] / 2 + 2 and p["width"] - 2 * p["side"] >= p["hole"] + 2
                and p["inset"] >= p["hole"] / 2 + 2 and p["height"] - p["inset"] - p["hole"] / 2 >= p["thickness"] + 2
                and p["foot"] >= p["thickness"] + 12)
    if group == "flange_raised_hub":
        return p["hub"] >= p["bore"] + 8 and p["outer"] >= p["hub"] + 12
    if group == "shaft_mid_collar":
        return p["collar"] >= p["diameter"] + 6 and p["length"] >= p["collar_width"] + 24
    return p["length"] >= p["step_length"] + 12 and p["step_depth"] <= p["height"] - 3


def new_geometry(group, p):
    """Analytic bounds, volume and probe points for the new constructions, written without the CAD construction."""
    area = lambda diameter: math.pi * (diameter / 2) ** 2
    e = 0.05
    if group == "plate_corner_holes":
        l, w, t, d, i = (p[k] for k in ("length", "width", "thickness", "hole", "inset"))
        probes = [q for x in (i, l - i) for y in (i, w - i) for q in void_probes((x, y, 0), d, t, 2)]
        probes.append(((l / 2, w / 2, t / 2), True))
        return (0, l, 0, w, 0, t), (l * w - 4 * area(d)) * t, probes
    if group == "bracket_twin_holes":
        f, w, t, h, d, i, s = (p[k] for k in ("foot", "width", "thickness", "height", "hole", "inset", "side"))
        probes = [q for y in (s, w - s) for q in void_probes((0, y, h - i), d, t, 0)]
        probes += [((t / 2, w / 2, h - e), True), ((f - e, w / 2, t / 2), True), ((f - e, w / 2, h - e), False)]
        return (0, f, 0, w, 0, h), (f * w + (h - t) * w - 2 * area(d)) * t, probes
    if group == "flange_raised_hub":
        outer, t, hub, rise, bore = (p[k] for k in ("outer", "thickness", "hub", "hub_height", "bore"))
        r, top = outer / 2, t + rise
        probes = list(void_probes((0, 0, 0), bore, top, 2))
        for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            for radius, z, material in ((hub / 2 - e, top - e, True), (hub / 2 + e, t + e, False),
                                        (r - e, t - e, True), (r - e, t + e, False)):
                probes.append(((sx * radius, sy * radius, z), material))
        return (-r, r, -r, r, 0, top), area(outer) * t + area(hub) * rise - area(bore) * top, probes
    if group == "shaft_mid_collar":
        l, d, c, cw = (p[k] for k in ("length", "diameter", "collar", "collar_width"))
        low, high, r = l / 2 - cw / 2, l / 2 + cw / 2, c / 2
        probes = [((0, 0, l / 2), True)]
        for sx, sy in ((1, 0), (0, 1)):
            for radius, z, material in ((r - e, low + e, True), (r - e, low - e, False), (r - e, high - e, True),
                                        (r - e, high + e, False), (d / 2 - e, e, True), (d / 2 + e, e, False),
                                        (d / 2 - e, l - e, True), (d / 2 + e, l - e, False)):
                probes.append(((sx * radius, sy * radius, z), material))
        return (-r, r, -r, r, 0, l), area(d) * (l - cw) + area(c) * cw, probes
    l, w, h, sl, sd = (p[k] for k in ("length", "width", "height", "step_length", "step_depth"))
    x, z = l - sl, h - sd
    probes = []
    for y in (e, w / 2, w - e):
        probes += [((x + e, y, h - e), False), ((x - e, y, h - e), True), ((l - e, y, z + e), False),
                   ((l - e, y, z - e), True), ((x + e, y, z + e), False)]
    return (0, l, 0, w, 0, h), l * w * h - sl * w * sd, probes


def expectation(key, p):
    """key is the construction name; the five pilot constructions use the benchmark's own checker."""
    if key in scale.FAMILIES:
        return expected_geometry(key, p)
    return new_geometry(key, p) if key in NEW else variant_expectation(key, p)


def program(group, p):
    if group not in NEW:
        return scale.program(group, p)
    assignments = "\n".join(f"{name} = {value!r}" for name, value in p.items())
    return f"import cadquery as cq\n\n{assignments}\n\n{NEW_PROGRAMS[group]}"


def prompt_text(group, p):
    shown = {k: f"{v * 100:g}" if k == "ratio" else f"{v:g}" for k, v in p.items()}
    return SEEN_WORDINGS[group].format(**shown)


def solid_key(group, params):
    return expectation(group, params)[:2]


def build():
    assert not set(SEEN_WORDINGS) & HOLDOUT_GROUPS and not set(NEW) & (HOLDOUT_GROUPS | set(scale.WORDINGS))
    held_tuples, held_solids, _ = scale.held_out()
    manifest = json.loads((ROOT / "cad-train-data" / "out" / "five-family-scale-v1" / "manifest.json").read_text())
    used_tuples, used_solids = set(held_tuples), list(held_solids)
    for row in manifest["rows"]:
        case = {"parameters": row["parameters"], "edit_parameter": row["edit_parameter"], "edits": row["edits_verified"]}
        for _, params in stages(case):
            used_tuples.add(tuple(sorted(params.items())))
            bounds, volume, _ = expectation(row["group"], params)
            used_solids.append((sorted(bounds[i + 1] - bounds[i] for i in (0, 2, 4)), volume))
    cases = []
    for tier, groups in (("seen", SEEN), ("unseen", UNSEEN)):
        for group in groups:
            rng = random.Random(f"{SEED}:{group}")
            editable = NEW_EDIT[group] if group in NEW else scale.EDITABLE[group]
            made = 0
            for _ in range(20000):
                if made == PER_GROUP[tier]:
                    break
                p = sample(group, rng)
                edits = [p[editable] - rng.randint(4, 12), p[editable] + rng.randint(6, 18)]
                case = {"id": f"dev-{tier}-{group}-{made + 1:02d}", "family": group if group in scale.FAMILIES else group.split("_")[0],
                        "group": group, "tier": tier, "prompt": prompt_text(group, p), "parameters": p,
                        "edit_parameter": editable, "edits": edits}
                all_stages = [params for _, params in stages(case)]
                if not all(valid(group, params) for params in all_stages):
                    continue
                if any(tuple(sorted(params.items())) in used_tuples for params in all_stages):
                    continue
                if any(scale.same_solid(*solid_key(group, params), used_solids) for params in all_stages):
                    continue
                problems = scale.lint(case["prompt"], p, scale.FIXED_PERCENT.get(group, ()))
                assert not problems, (group, problems, case["prompt"])
                used_tuples.update(tuple(sorted(params.items())) for params in all_stages)
                cases.append(case)
                made += 1
            assert made == PER_GROUP[tier], (group, made)
    # No dev prompt may reuse a training wording.
    mask = lambda text: re.sub(r"\d+(?:\.\d+)?", "#", text)
    rows = [json.loads(line) for split in ("train", "monitoring") for line in
            (ROOT / "cad-train-data" / "out" / "five-family-scale-v1" / f"{split}.jsonl").read_text().splitlines()]
    skeletons = {mask(row["instruction"].split("\n\n")[0]) for row in rows}
    assert not {mask(case["prompt"]) for case in cases} & skeletons
    CASES.parent.mkdir(exist_ok=True)
    with CASES.open("x") as sink:
        sink.write(json.dumps(cases, indent=1) + "\n")
    digest = hashlib.sha256(CASES.read_bytes()).hexdigest()
    CASES.with_suffix(".sha256").write_text(f"{digest}  cases_dev.json\n")
    print("wrote", len(cases), "cases:", dict(collections.Counter(c["tier"] for c in cases)), "| constructions:",
          len({c["group"] for c in cases}), "| sha256", digest[:16])


def in_docker(folder, programs):
    """{name: code} through the benchmark renderer; returns {name: step path or None}."""
    for name, code in programs.items():
        (folder / "programs" / name).mkdir(parents=True)
        (folder / "programs" / name / "original.py").write_text(code)
    (folder / "programs" / "status.json").write_text(json.dumps({name: {"original": "prepared"} for name in programs}))
    with contextlib.redirect_stdout(io.StringIO()):
        render(SimpleNamespace(run=folder, image="evocad-bench:cadquery-2.7"))
    outcomes = json.loads((folder / "steps" / "render.json").read_text())
    return {name: folder / "steps" / name / "original.step" if outcomes[f"{name}/original"]["status"] == "exported" else None
            for name in programs}


def verify(run):
    cases, digest = parse_cases(CASES)
    run.mkdir(parents=True, exist_ok=False)
    reference, controls = {}, {}
    for case in cases:
        group, editable = case["group"], case["edit_parameter"]
        code = program(group, case["parameters"])
        for stage, params in stages(case):
            source = code if stage == "original" else prepare_edit(code, editable, params[editable])
            reference[f"{case['id']}--{stage}"] = (group, params, source)
        _, edited = list(stages(case))[2]  # the larger edit
        if group in NEW:  # the position or size stays at its old value after the edit
            old, template = STALE[group]
            stale = prepare_edit(code, editable, edited[editable])
            assert stale.count(old) >= 1, (group, old)  # every use of the dependency is frozen
            controls[f"{case['id']}--stale"] = (group, edited, stale.replace(old, template.format(**case["parameters"])))
        controls[f"{case['id']}--unedited"] = (group, edited, code)  # the original part offered as the edited one
    report = {"case_sha256": digest}
    for label, items in (("reference", reference), ("control", controls)):
        steps = in_docker(run / label, {name: source for name, (_, _, source) in items.items()})
        results = {name: evaluate(steps[name], group, params, expectation) if steps[name] else ["not_exported"]
                   for name, (group, params, _) in items.items()}
        built_and_rejected = sum(bool(f) and f != ["not_exported"] for f in results.values())
        report[label] = {"total": len(results), "pass": sum(not f for f in results.values()),
                         "built_and_rejected": built_and_rejected, "failures": {n: f for n, f in results.items() if f} if label == "reference" else {},
                         "wrongly_accepted": [n for n, f in results.items() if not f] if label == "control" else [],
                         "stale_rejected_by_probes": sum(any(x.startswith("feature_probes") for x in f) for n, f in results.items() if n.endswith("--stale"))}
    (run / "verify.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    assert report["reference"]["pass"] == report["reference"]["total"] and not report["control"]["wrongly_accepted"]


def score(run):
    cases, digest = parse_cases(CASES)
    meta = json.loads((run / "run.json").read_text())
    assert meta["case_sha256"] == digest, "run used a different case file"
    results = {case["id"]: {stage: evaluate(run / "steps" / case["id"] / f"{stage}.step", case["group"], params, expectation)
                            for stage, params in stages(case)} for case in cases if case["id"] in meta["case_ids"]}
    summary = {}
    for tier in ("seen", "unseen"):
        mine = [results[c["id"]] for c in cases if c["tier"] == tier and c["id"] in results]
        summary[tier] = {"cases": len(mine), "original_pass": sum(not r["original"] for r in mine),
                         "all_stages_pass": sum(not any(r.values()) for r in mine),
                         "stages_pass": sum(not f for r in mine for f in r.values())}
    with (run / "score.json").open("x") as sink:
        sink.write(json.dumps({"case_sha256": digest, "development_set": True, **summary, "results": results}, indent=1) + "\n")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    for name in ("verify", "score"):
        sub.add_parser(name).add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build()
    else:
        (verify if args.command == "verify" else score)(args.run.resolve())
