"""Translate all class B rows in the strict family groups (EXP-091). Same prompt, model and settings as the 20-row test.
Sends only the German text to the owner's LAN Ollama. One attempt per row. Nothing is uploaded."""
import json, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, "scripts")
import c1_pilot20 as p

out = Path("external-data/classb-v1"); out.mkdir(exist_ok=False)
rows = [json.loads(line) for line in p.SOURCE.read_text().splitlines()]
picked = sorted(({**r, "pick_group": p.group(r["target"])} for r in rows if r["bemassung"] == "B" and p.group(r["target"])), key=lambda r: r["uid"])
(out / "selected.json").write_text(json.dumps(picked, indent=1, ensure_ascii=False) + "\n")
client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
digest = next(m["digest"] for m in json.load(client.open(f"{p.HOST}/api/tags", timeout=15))["models"] if m["name"] == p.MODEL)
print(len(picked), "rows", flush=True)
with (out / "translations.jsonl").open("x") as sink:
    for number, row in enumerate(picked, 1):
        body = {"model": p.MODEL, "messages": [{"role": "user", "content": p.INSTRUCTION + row["description"]}], "stream": False, "think": False,
                "keep_alive": "10m", "options": {"temperature": 0, "num_predict": 1024, "num_ctx": 4096, "seed": 20261201}}
        started = time.time()
        answer = json.load(client.open(urllib.request.Request(f"{p.HOST}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900))
        sink.write(json.dumps({"uid": row["uid"], "model": p.MODEL, "digest": digest, "seconds": round(time.time() - started, 1),
                               "done_reason": answer.get("done_reason"), "english": answer["message"]["content"].strip()}) + "\n")
        sink.flush()
        print(number, row["uid"], round(time.time() - started, 1), "s", answer.get("done_reason"), flush=True)
print("translation done", flush=True)
