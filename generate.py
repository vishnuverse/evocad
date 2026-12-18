"""Ask the model for one CadQuery program. It prints the program. It does not run it.
    python generate.py --base <Qwen3.5-4B folder> --adapter <MLX adapter folder> --parameter length "<part description>"
The request text must match the training format exactly."""
import argparse

SUFFIX = """

Return one complete Python program using CadQuery. Declare `{parameter}` as a top-level numeric literal in millimetres and derive dependent dimensions from it. Assign the final solid or Workplane to `result`. Do not export files or include explanations.

API constraints (CadQuery 2.7):
- Plane name strings accepted by cq.Workplane(): "XY", "YZ", "ZX", "XZ", "YX", "ZY", "front", "back", "left", "right", "top", "bottom".
- Import only cadquery; no other third-party imports.
- Output bare Python only: no markdown code fence, and no prose before or after the program.
- Keep the program under 80 lines."""


def request(description, parameter):
    return description.strip() + SUFFIX.format(parameter=parameter)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--parameter", required=True, help="the dimension that you will edit, for example length")
    parser.add_argument("description")
    args = parser.parse_args()
    from mlx_lm import load, stream_generate
    model, tokenizer = load(args.base, adapter_path=args.adapter)
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": request(args.description, args.parameter)}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False)
    print("".join(part.text for part in stream_generate(model, tokenizer, prompt, max_tokens=4096)))  # greedy


if __name__ == "__main__":
    main()
