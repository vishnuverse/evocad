"""Convert a PEFT LoRA adapter (AutoScientist export) to the mlx_lm adapter layout. python convert_peft_to_mlx.py <peft_dir> <out_dir>"""
import json, sys
from pathlib import Path
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
cfg = json.loads((src / "adapter_config.json").read_text())
r, alpha = cfg["r"], cfg["lora_alpha"]
tensors, layers = {}, set()
with safe_open(src / "adapter_model.safetensors", "np") as f:
    for k in f.keys():
        n = k.replace("base_model.model.model.language_model.layers", "language_model.model.layers")
        assert n != k, k
        layers.add(int(n.split(".layers.")[1].split(".")[0]))
        w = f.get_tensor(k).astype(np.float32)
        if ".lora_A.weight" in n: tensors[n.replace(".lora_A.weight", ".lora_a")] = np.ascontiguousarray(w.T)
        elif ".lora_B.weight" in n: tensors[n.replace(".lora_B.weight", ".lora_b")] = np.ascontiguousarray(w.T)
        else: raise SystemExit("unexpected key " + k)
save_file(tensors, str(out / "adapters.safetensors"))
(out / "adapter_config.json").write_text(json.dumps({
    "model": "mlx-community/Qwen3.5-4B-4bit", "fine_tune_type": "lora", "num_layers": max(layers) + 1,
    "lora_parameters": {"rank": r, "scale": alpha / r, "dropout": 0.0,
                        "keys": ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]}}, indent=1))
print(len(tensors), "tensors; layers", min(layers), "to", max(layers), "rank", r, "scale", alpha / r)
