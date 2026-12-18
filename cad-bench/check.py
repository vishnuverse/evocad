"""Verify original and edited STEP files for five part families. No model execution."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cadquery as cq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cad-plate-pilot"))
from plate_pilot import build as build_plate

DIMENSION_TOLERANCE_MM = 0.01
PROBE_OFFSET_MM = 0.05


def box(x, y, z):
    return cq.Workplane("XY").box(x, y, z, centered=False)


def cylinder(radius, height):
    return cq.Workplane("XY").circle(radius).extrude(height)


def bolt_centers(radius):
    return [(radius, 0), (0, radius), (-radius, 0), (0, -radius)]


def build_reference(family, p, station=None):
    """Build a reference. A supplied station simulates a stale edit dependency."""
    if family == "plate":
        right = p["length"] - p["inset"] if station is None else station
        spec = {"width": p["width"], "thickness": p["thickness"], "diameter": p["hole"],
                "holes": [{"mode": "fixed", "value": p["inset"]}, {"mode": "fixed", "value": right}]}
        return build_plate(spec, p["length"])
    if family == "bracket":
        z = p["height"] - p["inset"] if station is None else station
        cutter = cq.Workplane("YZ", origin=(-1, p["width"] / 2, z)).circle(p["hole"] / 2).extrude(p["thickness"] + 2)
        return box(p["foot"], p["width"], p["thickness"]).union(
            box(p["thickness"], p["width"], p["height"])
        ).cut(cutter)
    if family == "flange":
        radius = p["outer"] / 2
        bolt_radius = radius - p["inset"] if station is None else station
        part = cylinder(radius, p["thickness"]).cut(cylinder(p["bore"] / 2, p["thickness"]))
        for x, y in bolt_centers(bolt_radius):
            part = part.cut(cylinder(p["bolt"] / 2, p["thickness"]).translate((x, y, 0)))
        return part
    if family == "shaft":
        shoulder = p["length"] * p["ratio"] if station is None else station
        return cylinder(p["major"] / 2, shoulder).union(
            cylinder(p["minor"] / 2, p["length"] - shoulder).translate((0, 0, shoulder))
        )
    if family == "block":
        center = p["length"] / 2 if station is None else station
        pocket = box(p["pocket_x"], p["pocket_y"], p["depth"]).translate((
            center - p["pocket_x"] / 2, (p["width"] - p["pocket_y"]) / 2, p["height"] - p["depth"]
        ))
        return box(p["length"], p["width"], p["height"]).cut(pocket)
    raise ValueError(f"Unsupported family: {family}")


def void_probes(center, diameter, length, axial):
    """Check the intended opening, both ends and material immediately outside its edge."""
    probe_axes = [index for index in range(3) if index != axial]
    radius = diameter / 2
    for depth in (PROBE_OFFSET_MM, length / 2, length - PROBE_OFFSET_MM):
        center_at_depth = list(center)
        center_at_depth[axial] = depth
        yield tuple(center_at_depth), False
        for axis in probe_axes:
            for sign in (-1, 1):
                for allowance, material in ((-PROBE_OFFSET_MM, False), (PROBE_OFFSET_MM, True)):
                    probe = center_at_depth.copy()
                    probe[axis] += sign * (radius + allowance)
                    yield tuple(probe), material


def expected_geometry(family, p):
    """Derive independent geometric assertions from the written dimensions."""
    area = lambda diameter: math.pi * (diameter / 2) ** 2
    epsilon = PROBE_OFFSET_MM
    if family == "plate":
        l, w, t, d, s = (p[k] for k in ("length", "width", "thickness", "hole", "inset"))
        probes = [probe for x in (s, l - s) for probe in void_probes((x, 0, 0), d, t, 2)]
        return (0, l, -w / 2, w / 2, 0, t), (l * w - 2 * area(d)) * t, probes
    if family == "bracket":
        f, w, t, h, d, s = (p[k] for k in ("foot", "width", "thickness", "height", "hole", "inset"))
        probes = list(void_probes((0, w / 2, h - s), d, t, 0))
        probes.extend([((f / 2, w / 2, t / 2), True), ((f / 2, w / 2, (h + t) / 2), False),
                       ((t / 2, w / 4, (h + t) / 2), True)])
        return (0, f, 0, w, 0, h), (f * w + (h - t) * w - area(d)) * t, probes
    if family == "flange":
        d, t, bore, bolt, inset = (p[k] for k in ("outer", "thickness", "bore", "bolt", "inset"))
        r = d / 2
        openings = [(0, 0, bore), (r - inset, 0, bolt), (inset - r, 0, bolt),
                    (0, r - inset, bolt), (0, inset - r, bolt)]
        probes = [probe for x, y, hole in openings for probe in void_probes((x, y, 0), hole, t, 2)]
        return (-r, r, -r, r, 0, t), (area(d) - area(bore) - 4 * area(bolt)) * t, probes
    if family == "shaft":
        l, d, small, ratio = (p[k] for k in ("length", "major", "minor", "ratio"))
        r = d / 2
        z = l * ratio
        probes = [((r - epsilon, 0, z - epsilon), True), ((r - epsilon, 0, z + epsilon), False),
                  ((small / 2 - epsilon, 0, (z + l) / 2), True),
                  ((small / 2 + epsilon, 0, (z + l) / 2), False)]
        return (-r, r, -r, r, 0, l), area(d) * z + area(small) * (l - z), probes
    if family == "block":
        l, w, h, px, py, depth = (p[k] for k in ("length", "width", "height", "pocket_x", "pocket_y", "depth"))
        x, y, floor = l / 2, w / 2, h - depth
        probes = [((x, y, floor - epsilon), True), ((x, y, floor + epsilon), False),
                  ((x, y, h - epsilon), False)]
        for axis, half_width in enumerate((px / 2, py / 2)):
            for sign in (-1, 1):
                for allowance, material in ((-epsilon, False), (epsilon, True)):
                    point = [x, y, (floor + h) / 2]
                    point[axis] += sign * (half_width + allowance)
                    probes.append((tuple(point), material))
        return (0, l, 0, w, 0, h), l * w * h - px * py * depth, probes
    raise ValueError(f"Unsupported family: {family}")


def evaluate(path, family, parameters, expectation=expected_geometry):
    if not path.is_file():
        return ["missing_step"]
    try:
        shapes = cq.importers.importStep(str(path)).vals()
        if len(shapes) != 1:
            return ["invalid_or_multiple_solids"]
        shape = shapes[0]
        solids = shape.Solids()
        if not shape.isValid() or len(solids) != 1:
            return ["invalid_or_multiple_solids"]
        solid = solids[0]
        if shape.ShapeType() == "Compound" and any(item.ShapeType() != "Solid" for item in shape):
            return ["extra_geometry"]
        actual = solid.BoundingBox()
        bounds = (actual.xmin, actual.xmax, actual.ymin, actual.ymax, actual.zmin, actual.zmax)
        expected, volume, probes = expectation(family, parameters)
        failures = []
        if any(abs(x - y) > DIMENSION_TOLERANCE_MM for x, y in zip(bounds, expected, strict=True)):
            failures.append("placed_bounds")
        if not math.isclose(solid.Volume(), volume, rel_tol=0.0001, abs_tol=0.01):
            failures.append("material_volume")
        mismatches = sum(solid.isInside(point, 1e-5) != material for point, material in probes)
        if mismatches:
            failures.append(f"feature_probes:{mismatches}/{len(probes)}")
        return failures
    except (ValueError, RuntimeError, AttributeError) as error:
        return [f"invalid_step:{type(error).__name__}"]


def stages(case):
    yield "original", case["parameters"]
    for number, value in enumerate(case["edits"], 1):
        yield f"edit-{number:02d}", {**case["parameters"], case["edit_parameter"]: value}


def stale_station(family, p):
    return {"plate": lambda: p["length"] - p["inset"],
            "bracket": lambda: p["height"] - p["inset"],
            "flange": lambda: p["outer"] / 2 - p["inset"],
            "shaft": lambda: p["length"] * p["ratio"],
            "block": lambda: p["length"] / 2}[family]()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--self-check", action="store_true")
    source.add_argument("--steps", type=Path, help="Directory holding case-id/original.step, edit-01.step, edit-02.step")
    source.add_argument("--prompts", action="store_true", help="Print only model-facing requests, without labels")
    options = parser.parse_args()
    raw = (HERE / "cases.json").read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if checksum != (HERE / "cases.sha256").read_text().split()[0]:
        parser.exit(1, "Frozen case checksum mismatch.\n")
    cases = json.loads(raw)
    if options.prompts:
        prompts = [{"id": c["id"], "original": c["prompt"], "edit_parameter": c["edit_parameter"],
                    "edits": [c["edit_instruction"].format(value=value) for value in c["edits"]]} for c in cases]
        print(json.dumps(prompts, indent=2))
        return

    records = {}
    families = {}
    controls = 0
    with TemporaryDirectory(prefix="cad-bench-") as temp:
        for case in cases:
            family = case["family"]
            record = {}
            for name, params in stages(case):
                path = options.steps / case["id"] / f"{name}.step" if options.steps else Path(temp) / f"{case['id']}-{name}.step"
                if options.self_check:
                    cq.exporters.export(build_reference(family, params), str(path))
                record[name] = evaluate(path, family, params)
                if options.self_check and name != "original":
                    stale = stale_station(family, case["parameters"])
                    control = Path(temp) / "stale.step"
                    cq.exporters.export(build_reference(family, params, stale), str(control))
                    failure = evaluate(control, family, params)
                    if not any(item.startswith("feature_probes:") for item in failure):
                        parser.exit(1, f"Stale edit escaped feature checks: {case['id']}/{name} ({failure})\n")
                    controls += 1
            records[case["id"]] = record
            counts = families.setdefault(family, {"cases": 0, "original_pass": 0, "all_stages_pass": 0})
            counts["cases"] += 1
            counts["original_pass"] += not record["original"]
            counts["all_stages_pass"] += not any(record.values())
    print(json.dumps({"case_sha256": checksum, "cases": len(cases),
                      "original_pass": sum(not r["original"] for r in records.values()),
                      "all_stages_pass": sum(not any(r.values()) for r in records.values()),
                      "stages_pass": sum(not errors for r in records.values() for errors in r.values()),
                      "stale_edits_rejected": controls if options.self_check else None,
                      "by_family": families,
                      "results": records}, indent=2))
    if options.self_check and any(any(r.values()) for r in records.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
