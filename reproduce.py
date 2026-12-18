"""Repeat the checks without a model. Run from the repository root, with CadQuery 2.7.0 and Docker:
    docker build -t evocad-bench:cadquery-2.7 cad-bench/
    python reproduce.py
It works in a temporary copy and does not change the repository.
Model answers run only in the network-disabled Docker renderer."""
import hashlib, json, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOLDOUT = "cad-train-data/out/five-family-variants-v1/holdout.json"


def run(work, *args):
    done = subprocess.run([sys.executable, *args], cwd=work, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"FAILED: {' '.join(args)}\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}")
    return done.stdout


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    with tempfile.TemporaryDirectory(prefix="evocad-repro-", dir=ROOT.parent) as temp:  # under the home folder, so Docker can read it
        work = Path(temp) / "repo"
        shutil.copytree(ROOT, work)
        check = json.loads(run(work, "cad-bench/check.py", "--self-check"))
        print(f"1. checker control: {check['all_stages_pass']} of {check['cases']} correct parts pass, {check['stale_edits_rejected']} stale edits rejected")

        def check_run(saved_run):
            name = saved_run.name
            saved = json.loads((saved_run / "score.json").read_text())
            fresh_run = work / "fresh" / name
            shutil.copytree(saved_run, fresh_run, ignore=shutil.ignore_patterns("score.json"))
            part = name.split("-")[-2]  # bench, variant or dev
            cases = {"variant": str(work / HOLDOUT), "dev": str(work / "cad-bench/dev/cases_dev.json")}.get(part)
            run(work, "cad-bench/baseline.py", "prepare", "--run", str(fresh_run), *(["--cases", cases] if cases else []))
            run(work, "cad-bench/baseline.py", "render", "--run", str(fresh_run))
            if part == "bench":
                fresh = json.loads(run(work, "cad-bench/check.py", "--steps", str(fresh_run / "steps")))
            else:
                if part == "variant":
                    run(work, "cad-bench/diversity.py", "score", "--cases", cases, "--run", str(fresh_run))
                else:
                    run(work, "cad-bench/devset.py", "score", "--run", str(fresh_run))
                fresh = json.loads((fresh_run / "score.json").read_text())
            if part == "dev":
                passed = sum(fresh[t]["all_stages_pass"] for t in ("seen", "unseen"))
                total = sum(fresh[t]["cases"] for t in ("seen", "unseen"))
            else:
                passed, total = fresh["all_stages_pass"], fresh["cases"]
            same = {k: bool(v) for k, v in flat(fresh).items()} == {k: bool(v) for k, v in flat(saved).items()}
            print(flush=True, *[f"2. {name}: {passed} of {total} cases pass | each stage agrees with the saved score: {same}"])
            assert same, name


        # four runs at a time; each answer still builds in its own container
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(check_run, sorted((work / "results/runs").iterdir())))

        scale = work / "fresh-scale"
        run(work, "cad-train-data/gen_five_family_scale.py", "generate", "--output", str(scale))
        same = all(digest(scale / f) == digest(work / "cad-train-data/out/five-family-scale-v1" / f) for f in ("train.jsonl", "monitoring.jsonl"))
        print(f"3. own data made again, byte for byte: {same}")
        assert same

        wanted = digest(work / "external-data/dataset-v2/upload-train.csv")
        shutil.rmtree(work / "external-data/dataset-v2")
        run(work, "scripts/h2_assemble.py", "dataset-v2", "external-data/classb-v1/build-a")
        same = digest(work / "external-data/dataset-v2/upload-train.csv") == wanted
        print(f"4. training file of the final model assembled again, byte for byte: {same} ({wanted[:12]})")
        assert same
    print("all checks passed")


def flat(score):
    """Each stage of each case -> its list of failures."""
    return {(case, stage): failures for case, stages in score["results"].items() for stage, failures in stages.items()}


if __name__ == "__main__":
    main()
