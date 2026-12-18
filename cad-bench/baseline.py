"""Capture an MLX CAD baseline and prepare single-parameter CadQuery edits.

The render command executes prepared code in disposable Docker containers.
"""

import argparse
import ast
import hashlib
import json
import math
import platform
import re
import subprocess
import time
import urllib.request
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryFile

HERE = Path(__file__).resolve().parent
OLLAMA_URL = "http://127.0.0.1:11434"
FENCED_PYTHON = re.compile(r"^[ \t]*```(?:python|py)?[ \t]*\r?\n(.*?)^[ \t]*```[ \t]*$", re.M | re.S)
CONTAINER_EXPORT = """
import contextlib
import sys
import cadquery as cq

program = sys.stdin.read()
with contextlib.redirect_stdout(sys.stderr):
    scope = {"__name__": "__main__"}
    exec(compile(program, "<generated>", "exec"), scope)
    solid = scope["result"]
    cq.exporters.export(solid, "/tmp/result.step")
with open("/tmp/result.step", "rb") as step:
    sys.stdout.buffer.write(step.read(2 * 1024 * 1024 + 1))
"""


def extract_code(raw):
    """Accept plain Python or a single Python fence, optionally after reasoning."""
    answer = raw.rsplit("</think>", 1)[-1].strip()
    blocks = FENCED_PYTHON.findall(answer)
    if len(blocks) > 1:
        raise ValueError("multiple_code_blocks")
    code = (blocks[0] if blocks else answer).rstrip() + "\n"
    ast.parse(code)
    if not code.strip():
        raise ValueError("empty_code")
    return code


def prepare_edit(code, name, new_value):
    """Replace only the one top-level numeric declaration. Preserve all other bytes."""
    tree = ast.parse(code)
    matches = [n.value for n in tree.body if isinstance(n, (ast.Assign, ast.AnnAssign))
               and ((isinstance(n, ast.Assign) and len(n.targets) == 1
                     and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name)
                    or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == name))]
    writes = sum(isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)) and n.id == name
                 for n in ast.walk(tree))
    if len(matches) != 1 or writes != 1:
        raise ValueError("missing_or_multiple_edit_parameter_assignments")
    value = matches[0]
    if (not isinstance(value, ast.Constant) or type(value.value) not in (int, float)
            or not math.isfinite(value.value)):
        raise ValueError("edit_parameter_is_not_a_numeric_literal")
    lines = code.encode("utf-8").splitlines(keepends=True)
    index = value.lineno - 1
    lines[index] = lines[index][:value.col_offset] + repr(new_value).encode() + lines[index][value.end_col_offset:]
    return b"".join(lines).decode("utf-8")


def parse_cases(path=None):
    path = path or HERE / "cases.json"
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != path.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Frozen case checksum mismatch.")
    cases = json.loads(blob)
    if not isinstance(cases, list) or not cases:
        raise ValueError("Expected a non-empty list of benchmark cases.")
    ids = set()
    for case in cases:
        case_id = case.get("id") if isinstance(case, dict) else None
        if not isinstance(case_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", case_id):
            raise ValueError("Invalid benchmark case ID.")
        if case_id in ids:
            raise ValueError(f"Duplicate benchmark case ID: {case_id}")
        ids.add(case_id)
    return cases, digest


def request_for(case):
    return (
        f"{case['prompt']}\n\n"
        f"Return one complete Python program using CadQuery. Declare `{case['edit_parameter']}` "
        "as a top-level numeric literal in millimetres and derive dependent dimensions from it. "
        "Assign the final solid or Workplane to `result`. Do not export files or include explanations."
    )


def capture(args):
    if args.output.exists():
        raise ValueError(f"Run already exists: {args.output}")
    if not args.model.is_dir():
        raise ValueError(f"Model directory not found: {args.model}")
    cases, digest = parse_cases()
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
        if not cases:
            raise ValueError(f"Unknown case: {args.case}")

    import mlx.core as mx
    from mlx_lm import load, stream_generate

    config = json.loads((args.model / "config.json").read_text())
    quantization = config.get("quantization")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "source": "mlx_lm",
        "model_path": str(args.model.resolve()),
        "model_revision": args.revision,
        "configured_quantization": quantization,
        "precision": args.precision,
        "mlx": version("mlx"),
        "mlx_lm": version("mlx-lm"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "case_sha256": digest,
        "case_ids": [c["id"] for c in cases],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "thinking": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    start = time.perf_counter()
    model, tokenizer = load(str(args.model))
    metadata["load_seconds"] = round(time.perf_counter() - start, 6)
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")

    for case in cases:
        item = args.output / case["id"]
        item.mkdir()
        request = request_for(case)
        messages = [{"role": "user", "content": request}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        (item / "prompt.txt").write_text(prompt)
        mx.reset_peak_memory()
        started = time.perf_counter()
        first_token = None
        chunks = []
        last = None
        error = None
        try:
            for last in stream_generate(model, tokenizer, prompt, max_tokens=args.max_tokens):
                if first_token is None and last.generation_tokens:
                    first_token = time.perf_counter() - started
                chunks.append(last.text)
        except Exception as exc:
            # Record the failed attempt and any partial output before propagating the runtime error.
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            (item / "raw.txt").write_text("".join(chunks))
            details = {"case_id": case["id"], "wall_seconds": round(time.perf_counter() - started, 6),
                       "first_token_seconds": first_token, "peak_mlx_bytes": mx.get_peak_memory(),
                       "prompt_tokens": last.prompt_tokens if last else None,
                       "generation_tokens": last.generation_tokens if last else None,
                       "finish_reason": last.finish_reason if last else None, "inference_error": error}
            (item / "capture.json").write_text(json.dumps(details, indent=2) + "\n")
        print(f"{case['id']} captured with finish_reason={details['finish_reason']}", flush=True)


def capture_ollama(args):
    """Capture a local GGUF control without loading MLX or making a hosted request."""
    prompt_builder = request_for
    if args.representation == "fixed-profile-json":
        from structured import request_for as prompt_builder
    elif args.representation == "variant-json":
        from diversity import structured_request as prompt_builder
    elif args.representation == "cadquery-v2":
        from contract_v2 import request_for as prompt_builder

    if args.output.exists():
        raise ValueError(f"Run already exists: {args.output}")
    cases, digest = parse_cases(args.cases)
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
        if not cases:
            raise ValueError(f"Unknown case: {args.case}")
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with client.open(f"{OLLAMA_URL}/api/tags", timeout=10) as response:
        models = json.load(response)["models"]
    model = next((item for item in models if item["name"] == args.model), None)
    if model is None:
        raise ValueError(f"Ollama model not cached: {args.model}. Pass an exact tag from ollama list.")
    with client.open(f"{OLLAMA_URL}/api/version", timeout=10) as response:
        ollama_version = json.load(response)["version"]
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "source": "ollama",
        "representation": args.representation,
        "model_tag": args.model,
        "model_revision": model["digest"],
        "precision": model["details"]["quantization_level"],
        "ollama": ollama_version,
        "platform": platform.platform(),
        "case_sha256": digest,
        "case_ids": [c["id"] for c in cases],
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "thinking": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    options = {"temperature": 0, "num_predict": args.max_tokens}
    if args.num_ctx:
        options["num_ctx"] = metadata["num_ctx"] = args.num_ctx
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for case in cases:
        item = args.output / case["id"]
        item.mkdir()
        prompt = prompt_builder(case)
        (item / "prompt.txt").write_text(prompt)
        body = {"model": args.model, "messages": [{"role": "user", "content": prompt}], "think": False,
                "stream": True, "options": options}
        request = urllib.request.Request(f"{OLLAMA_URL}/api/chat", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        started = time.perf_counter()
        first_content = None
        chunks = []
        final = {}
        error = None
        try:
            with client.open(request, timeout=120) as response:
                for line in response:
                    if not line.strip():
                        continue
                    part = json.loads(line)
                    if part.get("error"):
                        raise ValueError(part["error"])
                    text = part.get("message", {}).get("content", "")
                    if text and first_content is None:
                        first_content = time.perf_counter() - started
                    chunks.append(text)
                    if part.get("done"):
                        final = part
                        break
            if not final:
                raise ValueError("Ollama stream ended without a completion marker.")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            (item / "raw.txt").write_text("".join(chunks))
            details = {"case_id": case["id"], "wall_seconds": round(time.perf_counter() - started, 6),
                       "first_content_seconds": first_content, "peak_ollama_bytes": None,
                       "prompt_tokens": final.get("prompt_eval_count"),
                       "generation_tokens": final.get("eval_count"),
                       "finish_reason": final.get("done_reason"), "inference_error": error}
            (item / "capture.json").write_text(json.dumps(details, indent=2) + "\n")
        print(f"{case['id']} captured with finish_reason={details['finish_reason']}", flush=True)


def capture_transformers(args):
    """Compare a local text model with and without a PEFT adapter on CPU."""
    import resource

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteriaList

    if args.output.exists():
        raise ValueError(f"Run already exists: {args.output}")
    if bool(args.adapter) != bool(args.adapter_revision):
        raise ValueError("Pass --adapter and --adapter-revision together.")
    cases, digest = parse_cases()
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            raise ValueError(f"Unknown case: {args.case}")

    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "source": "transformers_cpu", "model_path": str(args.model.resolve()),
        "model_revision": args.revision, "adapter_revision": args.adapter_revision,
        "precision": "fp32", "torch": version("torch"), "transformers": version("transformers"),
        "platform": platform.platform(), "case_sha256": digest,
        "case_ids": [case["id"] for case in cases], "max_tokens": args.max_tokens,
        "temperature": 0, "thinking": False, "created_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest = args.output / "run.json"
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    torch.set_num_threads(4)
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32)
    if args.adapter:
        from peft import LoraConfig, get_peft_model
        from peft.utils import load_peft_weights, set_peft_model_state_dict

        model = get_peft_model(model, LoraConfig.from_pretrained(args.adapter, local_files_only=True))
        weights = load_peft_weights(args.adapter, device="cpu", local_files_only=True)
        load = set_peft_model_state_dict(model, weights)
        missing_adapter = [name for name in load.missing_keys if ".lora_" in name]
        if missing_adapter or load.unexpected_keys:
            raise ValueError(f"Adapter mismatch: {missing_adapter=} {load.unexpected_keys=}")
        metadata["peft"] = version("peft")
        metadata["adapter_path"] = str(args.adapter.resolve())
    model.eval()
    metadata["load_seconds"] = round(time.perf_counter() - started, 6)
    eos = model.generation_config.eos_token_id
    eos_tokens = {eos} if isinstance(eos, int) else set(eos or [])
    if tokenizer.eos_token_id is not None:
        eos_tokens.add(tokenizer.eos_token_id)
    if not eos_tokens:
        raise ValueError("The checkpoint and tokenizer do not specify an EOS token.")
    metadata["eos_token_ids"] = sorted(eos_tokens)
    manifest.write_text(json.dumps(metadata, indent=2) + "\n")

    for case in cases:
        item = args.output / case["id"]
        item.mkdir()
        messages = [{"role": "user", "content": request_for(case)}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                               enable_thinking=False)
        (item / "prompt.txt").write_text(prompt)
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        prompt_count = inputs.input_ids.shape[-1]
        started = time.perf_counter()
        error = None
        generated = []
        finish = None
        first_token = None

        def record_tokens(input_ids, scores, **kwargs):
            nonlocal first_token, generated
            if first_token is None:
                first_token = time.perf_counter() - started
            generated = input_ids[0, prompt_count:].tolist()
            return False

        try:
            with torch.inference_mode():
                tokens = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_tokens,
                                        eos_token_id=metadata["eos_token_ids"], pad_token_id=tokenizer.pad_token_id,
                                        stopping_criteria=StoppingCriteriaList([record_tokens]))
            generated = tokens[0, prompt_count:].tolist()
            finish = "stop" if generated and generated[-1] in eos_tokens else "length"
        except (Exception, KeyboardInterrupt) as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            elapsed = time.perf_counter() - started
            (item / "raw.txt").write_text(tokenizer.decode(generated, skip_special_tokens=True))
            # ru_maxrss is a process high-water mark, in bytes on macOS and KiB on Linux.
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            details = {"case_id": case["id"], "wall_seconds": round(elapsed, 6),
                       "first_token_seconds": first_token,
                       "peak_process_rss_bytes": rss * (1 if platform.system() == "Darwin" else 1024),
                       "prompt_tokens": prompt_count, "generation_tokens": len(generated),
                       "finish_reason": finish, "inference_error": error}
            (item / "capture.json").write_text(json.dumps(details, indent=2) + "\n")
        print(f"{case['id']} captured with finish_reason={finish}", flush=True)


def prepare(args):
    cases, digest = parse_cases(args.cases)
    metadata = json.loads((args.run / "run.json").read_text())
    if metadata.get("representation", "cadquery") not in ("cadquery", "cadquery-v2"):
        raise ValueError("Use structured.py to render a fixed-profile JSON run.")
    if metadata["case_sha256"] != digest:
        raise ValueError("Run used a different benchmark checksum.")
    destination = args.run / "programs"
    destination.mkdir()
    statuses = {}
    for case in cases:
        case_id = case["id"]
        if case_id not in metadata["case_ids"]:
            continue
        folder = args.run / case_id
        capture_file = folder / "capture.json"
        if not capture_file.exists():
            statuses[case_id] = {"original": "missing_capture"}
            continue
        details = json.loads(capture_file.read_text())
        if details["inference_error"] or details["finish_reason"] != "stop":
            statuses[case_id] = {"original": "incomplete_generation"}
            continue
        try:
            code = extract_code((folder / "raw.txt").read_text())
        except (SyntaxError, ValueError) as exc:
            statuses[case_id] = {"original": "syntax_error" if isinstance(exc, SyntaxError) else str(exc)}
            continue
        program_folder = destination / case_id
        program_folder.mkdir()
        (program_folder / "original.py").write_text(code)
        result = {"original": "prepared"}
        for index, edit in enumerate(case["edits"], start=1):
            stage = f"edit-{index:02d}"
            try:
                revised = prepare_edit(code, case["edit_parameter"], edit)
            except ValueError as exc:
                result[stage] = str(exc)
            else:
                (program_folder / f"{stage}.py").write_text(revised)
                result[stage] = "prepared"
        statuses[case_id] = result
    (destination / "status.json").write_text(json.dumps(statuses, indent=2) + "\n")
    print(json.dumps(statuses, indent=2))


def render(args):
    """Execute prepared programs in independent containers with no host mounts."""
    subprocess.run(["docker", "image", "inspect", args.image], stdout=subprocess.DEVNULL,
                   check=True, timeout=10)
    programs = args.run / "programs"
    prepared = json.loads((programs / "status.json").read_text())
    destination = args.run / "steps"
    destination.mkdir()
    outcomes = {}
    for case, stages in prepared.items():
        case_path = destination / case
        case_path.mkdir()
        for stage, status in stages.items():
            source = programs / case / f"{stage}.py"
            if status != "prepared":
                continue
            name = f"evocad-{hashlib.sha256(str(case_path / stage).encode()).hexdigest()[:18]}"
            command = ["docker", "run", "--platform", "linux/amd64", "--pull", "never", "--rm", "-i", "--name", name,
                       "--network", "none", "--cap-drop", "ALL",
                       "--security-opt", "no-new-privileges=true", "--read-only",
                       "--user", "65534:65534", "--pids-limit", "64", "--memory", "768m",
                       "--cpus", "1", "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
                       "--ulimit", "fsize=4194304:4194304", "--log-driver", "none",
                       args.image, "python", "-B", "-c", CONTAINER_EXPORT]
            started = time.perf_counter()
            with TemporaryFile() as output, TemporaryFile() as errors:
                try:
                    completed = subprocess.run(command, input=source.read_bytes(), stdout=output, stderr=errors,
                                               check=False, timeout=25)
                except subprocess.TimeoutExpired:
                    subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10, check=False)
                    status = "timeout"
                else:
                    output.seek(0)
                    data = output.read(2 * 1024 * 1024 + 1)
                    if completed.returncode:
                        status = f"process_exit_{completed.returncode}"
                    elif len(data) > 2 * 1024 * 1024 or not data.startswith(b"ISO-10303-21;"):
                        status = "missing_or_invalid_export"
                    else:
                        (case_path / f"{stage}.step").write_bytes(data)
                        status = "exported"
                errors.seek(0)
                (case_path / f"{stage}.stderr").write_bytes(errors.read(8192))
            outcomes[f"{case}/{stage}"] = {"status": status, "wall_seconds": round(time.perf_counter() - started, 6)}
    (destination / "render.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    print(json.dumps(outcomes, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture", help="Record local greedy model completions")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--revision", required=True)
    run.add_argument("--precision", required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--case", help="Capture only this case for a smoke test")
    run.add_argument("--max-tokens", type=int, default=1536, choices=range(1, 8193), metavar="1..8192")
    run.set_defaults(handler=capture)
    ollama = commands.add_parser("capture-ollama", help="Record a local Ollama GGUF control")
    ollama.add_argument("--model", default="qwen3.5:4b")
    ollama.add_argument("--output", type=Path, required=True)
    ollama.add_argument("--case", help="Capture only this case for a smoke test")
    ollama.add_argument("--max-tokens", type=int, default=1536, choices=range(1, 8193), metavar="1..8192")
    ollama.add_argument("--num-ctx", type=int, help="Context window; omit to keep Ollama's default")
    ollama.add_argument("--representation", choices=("cadquery", "cadquery-v2", "fixed-profile-json", "variant-json"), default="cadquery")
    ollama.add_argument("--cases", type=Path, help="Alternate checksum-pinned case JSON")
    ollama.set_defaults(handler=capture_ollama)
    cpu = commands.add_parser("capture-transformers", help="Capture a local Transformers/PEFT CPU comparison")
    cpu.add_argument("--model", type=Path, required=True)
    cpu.add_argument("--revision", required=True)
    cpu.add_argument("--adapter", type=Path)
    cpu.add_argument("--adapter-revision")
    cpu.add_argument("--output", type=Path, required=True)
    cpu.add_argument("--case", help="Capture only this case for a smoke test")
    cpu.add_argument("--max-tokens", type=int, default=1536, choices=range(1, 8193), metavar="1..8192")
    cpu.set_defaults(handler=capture_transformers)
    program = commands.add_parser("prepare", help="Extract Python and prepare literal-only edits")
    program.add_argument("--run", type=Path, required=True)
    program.add_argument("--cases", type=Path, help="Alternate checksum-pinned case JSON")
    program.set_defaults(handler=prepare)
    execution = commands.add_parser("render", help="Export STEP files in Docker")
    execution.add_argument("--run", type=Path, required=True)
    execution.add_argument("--image", default="evocad-bench:cadquery-2.7")
    execution.set_defaults(handler=render)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (ValueError, OSError, ImportError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
