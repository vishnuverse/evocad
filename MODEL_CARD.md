---
license: apache-2.0
base_model: Qwen/Qwen3.5-4B
library_name: peft
pipeline_tag: text-generation
language:
- en
datasets:
- vishnuverse-in/evocad-text-to-cadquery
tags:
- cadquery
- text-to-cad
- lora
- code-generation
- mlx
---

# Evo CAD: text to editable CadQuery parts

A LoRA adapter for Qwen3.5 4B. It writes a CadQuery 2.7 program for a simple mechanical part. The program declares a named dimension. You can change that number and build the part again.

[Code and checks](https://github.com/vishnuverse/evocad) · [Dataset](https://huggingface.co/datasets/vishnuverse-in/evocad-text-to-cadquery) · Trained with Adaption AutoScientist

![Model outputs for five part designs, each with two dimension edits](images/trained-designs.png)

## Results

A case passes only if the first part **and** two dimension edits pass the geometry checks. Each case had one answer, with no retry and no repair.

| Test set | Cases | Base model | **Evo CAD** |
|---|---:|---:|---:|
| Benchmark: new sizes of trained part designs | 10 | 0 | **10** |
| Variant set: part designs not in training | 10 | 0 | **1** |
| Development set (used to select the model) | 30 | 0 | **20** |

> **Scope.** The model works for the part designs in its training data. It does not work reliably for new part designs.

The test sets are small. The same author wrote the training templates and the test sets. The base model used the same request text, software, precision and settings. Many base answers stopped at the length limit, and the other base answers had code that did not run.

### Part designs that are not in training

Left: expected part. Right: model output.

![Expected parts and model outputs for five new part designs](images/new-designs.png)

## Quick start (Apple silicon, MLX)

```bash
pip install mlx==0.32.5 mlx-lm==0.32.2
```

```bash
hf download vishnuverse-in/evocad-qwen35-4b-cadquery-lora --local-dir evocad
```

```bash
hf download Qwen/Qwen3.5-4B --local-dir qwen35-4b
```

```bash
python evocad/generate.py --base qwen35-4b --adapter evocad/mlx --parameter length "I need a flat plate with one corner at the origin: length 74 mm on X, width 43 mm on Y, thickness 6 mm on Z. Through the centre of the plate, mill 1 capsule-shaped opening aligned with X: 6 mm across and 42 mm from tip to tip."
```

This example is a **training** row. It is not a test result.

- State the sizes, positions, directions and origin in the description.
- Give the name of the one dimension that you will edit.
- `generate.py` adds the fixed request text and uses greedy output with thinking off.

**Safety:** the output is Python code. Run it only in an isolated environment without network access.

On an Apple M3 Pro, the median time for an answer was 9 to 11 seconds. The peak MLX memory was 9.22 GB.

## Files

| Path | Content | Tested |
|---|---|---|
| `mlx/adapters.safetensors` | MLX adapter | Yes. All results use it. |
| `adapter_model.safetensors` | PEFT adapter from the training platform | No. We did not test PyTorch and PEFT. |

In each `adapter_config.json`, we changed only the base model name.

| File | SHA-256 |
|---|---|
| `adapter_model.safetensors` | `076830f0eae4a223fb90163adadf7856a724fff80e4d7d4f3b09f98af51876a8` |
| `mlx/adapters.safetensors` | `1ba1cfa9bc3443ce8dd9dfd50347969cb4eb09160db3f04dc41544f3104c0ebd` |

## Training

| Item | Value |
|---|---|
| Platform | Adaption AutoScientist (Instruction Tuning, "Tiny") |
| Base model | `Qwen/Qwen3.5-4B` (our tests used revision `851bf6e8`) |
| Method | LoRA, rank 32, alpha 64, dropout 0 |
| Modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Passes through the data | 10 (220 steps) |
| Learning rate | 0.00005, cosine schedule, warmup 0.05, weight decay 0.01 |
| Training rows uploaded | 1,265 |
| Experiment ID | `20c758c3-64f1-4618-a79d-667c93573949` |

**Adaptive Data:** the platform processed the dataset with all recipes off. The training answers contain no text that the platform wrote.

**Row count:** the platform did not show how many rows the training used. One program from the last uploaded row came out exactly. Thus the training used rows after row 1,000.

## Data

| Part | Rows | Source |
|---|---:|---|
| Own rows | 1,080 | Templates for 9 part designs. All builds passed the checks. |
| Adapted rows | 185 | [CadQuery-Bauteilbeschreibungen-DE](https://huggingface.co/datasets/mc9901708/CadQuery-Bauteilbeschreibungen-DE) (CC BY 4.0), translated and checked |

An AI model examined 30 adapted rows. **No person reviewed the adapted rows.** We found no test prompt inside a training prompt.

### Data check with Adaption Visualize

We asked how many rows contain each of 8 code strings. [Visualize](https://adaptionlabs.ai/app/chat/visualize/bb330a68-5e84-4b28-87f6-4f1b1ecb924f) (sign-in can be necessary) counted **only the first 1,000 of 1,265 rows**.

| Code string | Visualize (1,000 rows) | Our count (1,265 rows) |
|---|---:|---:|
| `.box(` | 671 | 851 |
| `.union(` | 281 | 360 |
| `.slot2D(` | 237 | 303 |
| `.hole(` | 115 | 154 |
| `.cutBlind(` | 37 | 51 |
| `.cboreHole(`, `.cskHole(`, `.chamfer(` | 0 | 0 |

The chart shows a gap: no training program uses a counterbore, a countersink or a chamfer.

## Intended use and limits

Use the model for research on text-to-CAD with small models, or for a first draft of CadQuery code. A person or a program must check the geometry.

- Do not use it for production, safety or structural parts.
- It failed all development cases of 4 designs: block with an end step, bracket with twin holes, flange with a raised hub and shaft with a middle collar.
- English and millimetres only.
- In an earlier test with a different setup, the base model filled a fixed JSON format and passed 8 of 10 benchmark and 4 of 10 variant cases. That is not a direct comparison. On new designs, that method did better.
- We did not compare this model with specialized CAD models.

## Licence and credit

- Adapter and code: Apache 2.0.
- Base model: Qwen3.5 4B, Apache 2.0.
- Our own training rows: CC BY 4.0.
- Adapted rows: CC BY 4.0, credit to `mc9901708`.
