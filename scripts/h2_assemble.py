"""Filter the built German rows and write one upload file: our 1,080 rows plus the rows that pass every check.
    python h2_assemble.py <dataset name> <build folder> [<build folder> ...]      run from the project root, env cad-resize
Rules are fixed before the first filter run. Strict on purpose: a rejected good row costs less than a wrong row."""
import ast, collections, csv, hashlib, json, math, random, re, sys
from pathlib import Path
sys.path[:0] = ["cad-bench", "scripts"]
import c1_pilot20 as p
from contract_v2 import request_for

count = lambda pattern, text: len(re.findall(pattern, text, re.I))
DIRECTIONS = {"left": (r"\blink(?:s|e|en|er|em)?\b", r"(?<!is )(?<!are )(?<!be )\bleft(?:-hand)?\b"),
              "right": (r"\brecht(?:s|e|en|er|em)?\b", r"\bright\b(?![- ]angle)"),
              "front": (r"\b(?:vorn|vorne|vor|davor|vordere[mnrs]?)\b", r"\bfront\b"),
              "back": (r"\b(?:hinten|hinter|dahinter|hintere[mnrs]?)\b", r"\b(?:back|behind|rear)\b")}
GERMAN = r"[äöüßÄÖÜ]|\b(?:und|mit|auf|der|ein|eine|einer|Mitte|Bohrung|Tasche|durch)\b"

def design_guard(code):
    """Name the held-out or unseen test design that the whole part makes, else None."""
    calls = p.chain(code)
    names = [m for m, _ in calls]
    disc = names[1:3] == ["circle", "extrude"]
    after = calls[3 if disc else 2:]
    ops = [m for m, _ in after if m in {"hole", "cboreHole", "cskHole", "cutThruAll", "cutBlind", "extrude", "fillet", "chamfer", "shell"}]
    value = lambda node: [ast.literal_eval(a) for a in node.args]
    first = {m: value(n) for m, n in after if m in {"rarray", "pushPoints", "rect", "slot2D"}}
    if disc:
        if ops.count("extrude") == 1 and set(ops) <= {"extrude", "hole"} and ops.count("hole") <= 1:
            return "hub_collar_or_stepped_disc"
        if ops == ["cutBlind"] and [m for m, _ in after].count("circle") == 2:
            return "annular_groove"
        return None
    if ops == ["hole"]:
        grid = first.get("rarray")
        if (grid and grid[2:] == [2, 2]) or len(first.get("pushPoints", [[[]]])[0]) == 4:
            return "corner_holes"
    if ops == ["cutThruAll"] and "rect" in first and "slot2D" not in first:
        return "through_window"
    if ops == ["cutThruAll"] and "slot2D" in first:
        points = first.get("pushPoints", [[[]]])[0]
        if (first.get("rarray", [0, 0, 0, 0])[2:] == [1, 2]) or (len(points) == 2 and points[0][1] != points[1][1]):
            return "slot_pair"
    if ops == ["cutBlind"] and "rect" in first and math.isclose(first["rect"][1], value(calls[1][1])[1], abs_tol=0.01):
        return "full_width_step"
    return None

name, builds = sys.argv[1], [Path(a) for a in sys.argv[2:]]
out = Path("external-data") / name; out.mkdir(exist_ok=False)
test_solids = json.loads(Path(sys.argv[0]).with_name("h3-our-solids.json").read_text())
selected = {}
for build in builds:
    selected.update({r["uid"]: r for r in json.loads((build.parent / "selected.json").read_text())})
reasons, kept, seen = collections.Counter(), [], set()
for build in builds:
    for shard in sorted(build.glob("results-*.json")):
        for r in json.loads(shard.read_text()):
            row = selected[r["uid"]]
            checks = r["checks"]
            why = None
            if not (len(checks) == 4 and all(checks.values())):
                why = "build_check:" + ",".join(k for k, v in checks.items() if not v)
            elif r["done_reason"] != "stop":
                why = "translation_cut_off"
            elif p.numbers(row["description"]) != p.numbers(r["translation"]):
                why = "numbers_differ"
            elif re.search(GERMAN, r["translation"]):
                why = "german_left"
            elif any(count(de, row["description"]) != count(en, r["translation"]) for de, en in DIRECTIONS.values()):
                why = "direction_words_differ"
            elif design_guard(r["target"]):
                why = "test_design:" + design_guard(r["target"])
            else:
                dims = sorted(map(float, ast.literal_eval(str(row["ref_dims"]))))
                if any(all(abs(x - y) <= 0.05 for x, y in zip(dims, d)) and math.isclose(float(row["ref_vol"]), v, rel_tol=0.001) for _, d, v in test_solids):
                    why = "same_solid_as_a_test"
                else:
                    prompt = request_for({"prompt": r["prompt"], "edit_parameter": r["edit_parameter"]})
                    if prompt in seen:
                        why = "duplicate_prompt"
            if why:
                reasons[why] += 1
                continue
            seen.add(prompt)
            kept.append({"uid": r["uid"], "kind": r["kind"], "target": r["target"], "german": row["description"], "prompt": prompt, "completion": r["program"]})
ours = list(csv.DictReader(open("cad-train-data/out/five-family-scale-v1/upload-train-shuffled.csv", newline="")))
strip = not ours[0]["completion"].endswith("\n")
mixed = ours + [{"prompt": k["prompt"], "completion": k["completion"].rstrip("\n") if strip else k["completion"]} for k in kept]
random.Random(f"20261201:{name}").shuffle(mixed)
with (out / "upload-train.csv").open("x", newline="") as sink:
    writer = csv.DictWriter(sink, fieldnames=["prompt", "completion"]); writer.writeheader(); writer.writerows(mixed)
assert len(list(csv.DictReader(open(out / "upload-train.csv", newline="")))) == len(ours) + len(kept)
(out / "outside-rows.json").write_text(json.dumps(kept, indent=1, ensure_ascii=False) + "\n")
summary = {"ours": len(ours), "outside_kept": len(kept), "total": len(mixed), "rejected": dict(reasons.most_common()),
           "outside_kinds": dict(collections.Counter(k["kind"] for k in kept)), "unique_outside_code": len({k["target"] for k in kept}),
           "sha256": hashlib.sha256((out / "upload-train.csv").read_bytes()).hexdigest(),
           "attribution": "Outside rows adapted from mc9901708/CadQuery-Bauteilbeschreibungen-DE (rev 07509d62), CC BY 4.0. Changes: machine translation to English (qwen3:32b), added coordinate sentences, named base dimensions, filtering."}
(out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(json.dumps(summary, indent=1))
