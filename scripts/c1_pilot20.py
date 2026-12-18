"""20-row conversion test of the outside German rows (EXP-089). Nothing is uploaded or trained.

Pass rules, fixed before the first translation. A row passes the automatic checks only if:
  build   original line and converted program each export one solid in the Docker renderer;
  same    the original volume agrees with the author's ref_vol (0.1%), and original and converted solids
          differ by at most 0.001% of the volume (symmetric difference);
  edit    the converted program with the edit parameter + 10 mm exports one solid that is 10 mm longer on X
          (box) or wider on X and Y (disc);
  numbers German and English texts hold the same multiset of numbers.
A person-style reading of each English text against its code is a separate check, recorded afterwards.
One translation per row, temperature 0, no retries, no manual edits.

    python c1_pilot20.py translate      (Ollama on the owner's LAN server; sends only the German text)
    python c1_pilot20.py build          (run from the project root, env cad-resize)
"""
import ast, collections, hashlib, json, math, random, re, sys, time, urllib.request
from pathlib import Path

SOURCE = Path("external-data/mc9901708-cadquery-de-07509d62/CADQUERY_TRAIN_CLEAN.jsonl")
OUT = Path("external-data/pilot20-v1")
HOST, MODEL = __import__("os").environ.get("OLLAMA_URL", "http://localhost:11434"), "qwen3:32b"
PLAIN = {"Workplane", "box", "circle", "extrude", "faces", "workplane", "center", "pushPoints", "hole", "rect", "cutBlind", "cutThruAll", "rarray", "polarArray", "slot2D"}
GROUPS = ("box_holes", "box_pockets", "box_slots", "disc_holes")
INSTRUCTION = ("Translate this German description of a mechanical part into plain English. Keep every number and write decimals with a point. "
               "Use these terms: links = left, rechts = right, vorn or vorne = front, hinten = back, Tasche = pocket, Langloch = slot, "
               "Restboden = remaining floor thickness, Lochkreis or Teilkreis = bolt circle, Bohrung = hole. "
               "Do not add, remove, calculate or explain anything. Reply with the translation only.\n\n")
FRAME = {"box": "The base body is a box centred at the origin on all three axes, with its length along X, width along Y and height along Z.",
         "disc": "The base body is a disc on the Z axis with its bottom face at Z=0."}
DIRECTIONS = " Right means +X, left means -X, back means +Y, front means -Y and top means +Z."

def chain(code):
    node, calls = ast.parse(code).body[0], []
    cur = node.value
    while isinstance(cur, ast.Call):
        calls.append((cur.func.attr, cur))
        cur = cur.func.value
    assert cur.id == "cq"
    return calls[::-1]

def group(code):
    calls = chain(code)
    names = [m for m, _ in calls]
    if set(names) - PLAIN or any(ast.literal_eval(n.args[0]) != ">Z" for m, n in calls if m == "faces"):
        return None
    disc = names[1:3] == ["circle", "extrude"]
    if not disc and names[1:2] != ["box"]:
        return None
    after = names[3 if disc else 2:]
    if "extrude" in after:
        return None
    if disc:
        return "disc_holes" if "hole" in after else None
    if "hole" in after and not {"rect", "slot2D"} & set(after):
        return "box_holes"
    if "rect" in after and "cutBlind" in after:
        return "box_pockets"
    return "box_slots" if "slot2D" in after else None

def selected():
    rows = [json.loads(line) for line in SOURCE.read_text().splitlines()]
    picked = []
    for name in GROUPS:
        pool = sorted((r for r in rows if r["bemassung"] in "AB" and group(r["target"]) == name), key=lambda r: r["uid"])
        seen, mine = set(), []
        for row in random.Random(f"20261201:pilot20:{name}").sample(pool, len(pool)):
            if row["target"] not in seen and len(mine) < 5:
                seen.add(row["target"]); mine.append({**row, "pick_group": name})
        picked += mine
    return picked

def convert(row):
    """Name the base-body sizes; every other value stays as written. Returns (program, edit_parameter, values)."""
    tree = ast.parse(row["target"])
    cur, found = tree.body[0].value, {}
    while isinstance(cur, ast.Call):
        found[cur.func.attr] = cur          # the last assignment wins, so base-body calls (innermost) remain
        cur = cur.func.value
    if row["pick_group"] == "disc_holes":
        radius, thickness = (ast.literal_eval(found[k].args[0]) for k in ("circle", "extrude"))
        values = {"diameter": radius * 2, "thickness": thickness}
        found["circle"].args = [ast.parse("diameter / 2", mode="eval").body]
        found["extrude"].args = [ast.Name("thickness")]
        edit = "diameter"
    else:
        sizes = [ast.literal_eval(a) for a in found["box"].args]
        values = dict(zip(("length", "width", "height"), sizes))
        found["box"].args = [ast.Name(k) for k in values]
        edit = "length"
    head = "\n".join(f"{k} = {v!r}" for k, v in values.items())
    return f"import cadquery as cq\n\n{head}\n\n{ast.unparse(tree)}\n", edit, values

numbers = lambda text: collections.Counter(round(float(x.replace(",", ".")), 4) for x in re.findall(r"\d+(?:[.,]\d+)?", text))

def translate():
    OUT.mkdir(exist_ok=False)
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    tags = json.load(client.open(f"{HOST}/api/tags", timeout=15))["models"]
    digest = next(m["digest"] for m in tags if m["name"] == MODEL)
    rows = selected()
    (OUT / "selected.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    with (OUT / "translations.jsonl").open("x") as sink:
        for row in rows:
            body = {"model": MODEL, "messages": [{"role": "user", "content": INSTRUCTION + row["description"]}], "stream": False, "think": False,
                    "options": {"temperature": 0, "num_predict": 1024, "num_ctx": 4096, "seed": 20261201}}
            started = time.time()
            answer = json.load(client.open(urllib.request.Request(f"{HOST}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900))
            record = {"uid": row["uid"], "model": MODEL, "digest": digest, "seconds": round(time.time() - started, 1), "done_reason": answer.get("done_reason"),
                      "english": answer["message"]["content"].strip()}
            sink.write(json.dumps(record) + "\n"); sink.flush()
            print(row["uid"], record["seconds"], "s", record["done_reason"], flush=True)

def build():
    sys.path[:0] = ["cad-bench"]
    import cadquery as cq
    from baseline import prepare_edit
    from devset import in_docker
    rows = json.loads((OUT / "selected.json").read_text())
    english = {r["uid"]: r for r in map(json.loads, (OUT / "translations.jsonl").read_text().splitlines())}
    programs, made = {}, {}
    for number, row in enumerate(rows, 1):
        key = f"row-{number:02d}"
        program, edit, values = convert(row)
        made[key] = (row, program, edit, values)
        programs[f"{key}--original"] = "import cadquery as cq\n" + row["target"] + "\n"
        programs[f"{key}--converted"] = program
        programs[f"{key}--edit"] = prepare_edit(program, edit, round(values[edit] + 10, 4))
    steps = in_docker(OUT.resolve() / "render", programs)
    def solid(path):
        if path is None:
            return None
        shapes = cq.importers.importStep(str(path)).vals()
        return shapes[0] if len(shapes) == 1 and shapes[0].isValid() and len(shapes[0].Solids()) == 1 else None
    results = []
    for key, (row, program, edit, values) in made.items():
        a, b, c = (solid(steps[f"{key}--{s}"]) for s in ("original", "converted", "edit"))
        checks = {"build": a is not None and b is not None, "same": False, "edit": False,
                  "numbers": numbers(row["description"]) == numbers(english[row["uid"]]["english"])}
        if checks["build"]:
            difference = a.cut(b).Volume() + b.cut(a).Volume()
            checks["same"] = math.isclose(a.Volume(), float(row["ref_vol"]), rel_tol=0.001) and difference <= 1e-5 * a.Volume()
            if c is not None:
                before, after = b.BoundingBox(), c.BoundingBox()
                grown = [after.xlen - before.xlen] + ([after.ylen - before.ylen] if row["pick_group"] == "disc_holes" else [])
                checks["edit"] = all(abs(g - 10) <= 0.01 for g in grown)
        kind = "disc" if row["pick_group"] == "disc_holes" else "box"
        text = f"{english[row['uid']]['english']}\n\n{FRAME[kind]}{DIRECTIONS}"
        results.append({"key": key, "uid": row["uid"], "group": row["pick_group"], "class": row["bemassung"], "checks": checks, "auto_pass": all(checks.values()),
                        "edit_parameter": edit, "german": row["description"], "english": text, "program": program,
                        "german_only_numbers": sorted((numbers(row["description"]) - numbers(english[row["uid"]]["english"])).elements()),
                        "english_only_numbers": sorted((numbers(english[row["uid"]]["english"]) - numbers(row["description"])).elements())})
    with (OUT / "results.json").open("x") as sink:
        sink.write(json.dumps(results, indent=1, ensure_ascii=False) + "\n")
    print({k: sum(r["checks"][k] for r in results) for k in ("build", "same", "edit", "numbers")}, "| auto pass", sum(r["auto_pass"] for r in results), "of", len(results))

if __name__ == "__main__":
    {"translate": translate, "build": build}[sys.argv[1]]()
