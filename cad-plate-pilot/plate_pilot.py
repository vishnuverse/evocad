"""Translate plate requests to a bounded JSON format and verify STEP geometry."""

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import cadquery as cq
from OCP.BRepAdaptor import BRepAdaptor_Surface


DIMENSIONS = ("length", "width", "thickness", "diameter")
MODES = ("fixed", "from_right", "fraction")
NUMBER = {"type": "number"}
SCHEMA = {
    "type": "object",
    "properties": {
        **{key: NUMBER for key in DIMENSIONS},
        "holes": {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "items": {
                "type": "object",
                "properties": {"mode": {"enum": list(MODES)}, "value": NUMBER},
                "required": ["mode", "value"],
                "additionalProperties": False,
            },
        },
    },
    "required": [*DIMENSIONS, "holes"],
    "additionalProperties": False,
}
SYSTEM = (
    "Encode the requested plate as JSON matching the supplied schema. All dimensions "
    "are millimeters. Holes are centered across the width and go through the plate. "
    "For each hole, choose the rule that still holds after the length changes. The "
    "left end is x=0 and the right end is x=length. Mode fixed means x=value mm "
    "from the left end. Mode from_right means x=length minus value mm. Mode "
    "fraction means x=length times value, with value between 0 and 1. "
    "The diameter field is the hole diameter. Return only JSON."
)


def near(actual, expected):
    return math.isclose(actual, expected, rel_tol=0, abs_tol=1e-4)


def positive_number(value, limit):
    return type(value) in (int, float) and 0 < value <= limit


def validate(spec):
    if not isinstance(spec, dict) or spec.keys() != set(SCHEMA["required"]):
        raise ValueError("Expected exactly length, width, thickness, diameter and holes")
    if any(not positive_number(spec[key], 10_000) for key in DIMENSIONS):
        raise ValueError("Dimensions must be positive and at most 10,000 mm")
    holes = spec["holes"]
    if not isinstance(holes, list) or len(holes) != 2:
        raise ValueError("Exactly two hole rules are required")
    for hole in holes:
        if not isinstance(hole, dict) or hole.keys() != {"mode", "value"}:
            raise ValueError("Each hole must contain exactly mode and value")
        mode, value = hole["mode"], hole["value"]
        if mode not in MODES or not positive_number(value, 10_000):
            raise ValueError("Invalid hole mode or value")
        if mode == "fraction" and value >= 1:
            raise ValueError("A fractional station must be strictly between 0 and 1")


def build(spec, length):
    stations = []
    for hole in spec["holes"]:
        mode, value = hole["mode"], hole["value"]
        station = {"fixed": value, "from_right": length - value, "fraction": length * value}
        stations.append(station[mode])
    radius = spec["diameter"] / 2
    if (
        spec["width"] <= 2 * radius
        or any(not radius < x < length - radius for x in stations)
        or abs(stations[0] - stations[1]) <= 2 * radius
    ):
        raise ValueError("Holes overlap each other or touch or cross a plate edge")
    return (
        cq.Workplane("XY")
        .box(length, spec["width"], spec["thickness"], centered=(False, True, False))
        .faces(">Z").workplane(centerOption="ProjectedOrigin")
        .pushPoints([(x, 0) for x in stations]).hole(spec["diameter"])
    )


def inspect_step(path, dimensions, expected_x):
    shape = cq.importers.importStep(str(path)).val()
    box = shape.BoundingBox()
    actual_dimensions = (box.xlen, box.ylen, box.zlen)
    holes = []
    for face in shape.Faces():
        if face.geomType() != "CYLINDER":
            continue
        cylinder = BRepAdaptor_Surface(face.wrapped).Cylinder()
        axis = cylinder.Axis()
        if near(abs(axis.Direction().Z()), 1):
            start = axis.Location()
            face_box = face.BoundingBox()
            holes.append((start.X() - box.xmin, start.Y(), 2 * cylinder.Radius(),
                          face_box.zmin, face_box.zmax))
    holes.sort()
    failures = []
    if not shape.isValid() or len(shape.Solids()) != 1:
        failures.append("invalid_solid")
    if not all(near(a, b) for a, b in zip(actual_dimensions, dimensions[:3])):
        failures.append("outer_dimensions")
    if len(holes) != 2:
        failures.append("hole_count")
    elif not all(near(hole[0], x) for hole, x in zip(holes, expected_x)):
        failures.append("hole_stations")
    if any(not near(hole[1], (box.ymin + box.ymax) / 2) for hole in holes):
        failures.append("centerline")
    if any(not near(hole[2], dimensions[3]) for hole in holes):
        failures.append("diameter")
    if any(not (near(hole[3], box.zmin) and near(hole[4], box.zmax)) for hole in holes):
        failures.append("through_holes")
    return {
        "expected_dimensions_and_diameter_mm": dimensions,
        "measured_dimensions_mm": [round(x, 6) for x in actual_dimensions],
        "expected_hole_stations_mm": expected_x,
        "measured_hole_stations_mm": [round(hole[0], 6) for hole in holes],
        "measured_hole_diameters_mm": [round(hole[2], 6) for hole in holes],
        "failures": failures,
        "passed": not failures,
    }


def evaluate(spec, case, output):
    validate(spec)
    lengths = [case["gold"][0], *case["lengths"]]
    results = []
    for index, (length, stations) in enumerate(zip(lengths, case["stations"])):
        try:
            part = build(spec, spec["length"] if index == 0 else length)
            path = output / f'{case["id"]}_{index}.step'
            cq.exporters.export(part, str(path))
            result = inspect_step(path, [length, *case["gold"][1:]], stations)
            result["step"] = path.name
        except Exception as error:
            result = {"passed": False, "failures": ["geometry_build"], "error": str(error)}
        results.append({"target_length_mm": length, **result})
    return results


def controls(output):
    spec = dict(length=80, width=40, thickness=4, diameter=5, holes=[
        {"mode": "fixed", "value": 10}, {"mode": "from_right", "value": 10},
    ])
    case = dict(id="control_linked", gold=[80, 40, 4, 5], lengths=[60, 120],
                stations=[[10, 70], [10, 50], [10, 110]])
    linked = evaluate(spec, case, output)
    spec["holes"][1] = {"mode": "fixed", "value": 70}
    fixed = evaluate(spec, {**case, "id": "control_fixed"}, output)
    if [r["failures"] for r in linked] != [[], [], []]:
        raise RuntimeError(f"Linked control failed: {linked}")
    if [r["failures"] for r in fixed] != [[], ["geometry_build"], ["hole_stations"]]:
        raise RuntimeError(f"Fixed control behaved unexpectedly: {fixed}")
    return {"linked": linked, "fixed": fixed}


def predict(model, prompt, structured):
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": 42, "num_predict": 512},
    }
    if structured:
        payload["format"] = SCHEMA
    request = urllib.request.Request(
        "http://127.0.0.1:11434/api/chat", json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=90) as stream:
        return json.load(stream)["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--controls-only", action="store_true")
    parser.add_argument("--unconstrained", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "model": args.model,
        "cadquery_version": cq.__version__,
        "structured_decoding": not args.unconstrained,
        "controls": controls(args.output),
        "cases": [],
    }
    print("Controls matched expected outcomes", flush=True)
    if not args.controls_only:
        cases = json.loads(Path(__file__).with_name("cases.json").read_text())
        for case in cases:
            result = dict(case)
            start = time.monotonic()
            try:
                result["raw_model_output"] = predict(args.model, case["prompt"], not args.unconstrained)
                result["spec"] = json.loads(result["raw_model_output"])
                result["geometry"] = evaluate(result["spec"], case, args.output)
            except (ValueError, OSError) as error:
                result["error"] = str(error)
            result["elapsed_seconds"] = round(time.monotonic() - start, 2)
            report["cases"].append(result)
            outcome = ["pass" if r["passed"] else r["failures"] for r in result.get("geometry", [])]
            print(case["id"], outcome or result.get("error"), flush=True)
            save_report(report, args.output)
    save_report(report, args.output)


def save_report(report, output):
    (output / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
