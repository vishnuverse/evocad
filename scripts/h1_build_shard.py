"""Convert and build one shard of translated rows in the Docker renderer (same checks as c1_pilot20 build).
    python h1_build_shard.py <set folder> <shard> <of>      run from the project root, env cad-resize
Only rows that have a translation at start time are taken. Writes <set>/build-<tag>/results-<shard>.json."""
import json, math, sys
from pathlib import Path
sys.path[:0] = ["cad-bench", "scripts"]
import cadquery as cq
import c1_pilot20 as p
from baseline import prepare_edit
from devset import in_docker

folder, shard, of, tag = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rows = json.loads((folder / "selected.json").read_text())
english = {r["uid"]: r for r in map(json.loads, (folder / "translations.jsonl").read_text().splitlines())}
mine = [r for r in rows if r["uid"] in english][shard::of]
out = folder / f"build-{tag}"; out.mkdir(exist_ok=True)

def solid(path):
    if path is None:
        return None
    try:
        shapes = cq.importers.importStep(str(path)).vals()
        return shapes[0] if len(shapes) == 1 and shapes[0].isValid() and len(shapes[0].Solids()) == 1 else None
    except (ValueError, RuntimeError, AttributeError):
        return None

programs, made, results = {}, {}, []
for number, row in enumerate(mine):
    key = f"s{shard}-{number:04d}"
    try:
        program, edit, values = p.convert(row)
        edited = prepare_edit(program, edit, round(values[edit] + 10, 4))
    except Exception as error:  # a row that cannot be converted is a failed row
        results.append({"uid": row["uid"], "checks": {"convert": False}, "error": f"{type(error).__name__}: {error}"[:200]})
        continue
    made[key] = (row, program, edit)
    programs.update({f"{key}--original": "import cadquery as cq\n" + row["target"] + "\n", f"{key}--converted": program, f"{key}--edit": edited})
steps = in_docker(out.resolve() / f"render-{shard}", programs)
for key, (row, program, edit) in made.items():
    a, b, c = (solid(steps[f"{key}--{s}"]) for s in ("original", "converted", "edit"))
    checks = {"convert": True, "build": a is not None and b is not None, "same": False, "edit": False}
    if checks["build"]:
        try:
            difference = a.cut(b).Volume() + b.cut(a).Volume()
            checks["same"] = math.isclose(a.Volume(), float(row["ref_vol"]), rel_tol=0.001) and difference <= 1e-5 * a.Volume()
        except Exception:
            pass
        if c is not None:
            before, after = b.BoundingBox(), c.BoundingBox()
            grown = [after.xlen - before.xlen] + ([after.ylen - before.ylen] if row["pick_group"] == "disc_holes" else [])
            checks["edit"] = all(abs(g - 10) <= 0.01 for g in grown)
    kind = "disc" if row["pick_group"] == "disc_holes" else "box"
    results.append({"uid": row["uid"], "checks": checks, "kind": kind, "edit_parameter": edit, "program": program, "target": row["target"],
                    "german": row["description"], "translation": english[row["uid"]]["english"], "done_reason": english[row["uid"]]["done_reason"],
                    "prompt": f"{english[row['uid']]['english']}\n\n{p.FRAME[kind]}{p.DIRECTIONS}"})
(out / f"results-{shard}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
print("shard", shard, "rows", len(mine), "pass build checks", sum(all(r["checks"].values()) and len(r["checks"]) == 4 for r in results), flush=True)
