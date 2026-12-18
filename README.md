# Evo CAD: text to editable CadQuery parts

A small model writes a CadQuery program for a mechanical part. We change one dimension, build the part again and check the geometry.

[**Model**](https://huggingface.co/vishnuverse-in/evocad-qwen35-4b-cadquery-lora) · [**Kaggle**](https://www.kaggle.com/models/vishnuversein/evocad-qwen35-4b-cadquery-lora) · [**Dataset**](https://huggingface.co/datasets/vishnuverse-in/evocad-text-to-cadquery) · [**Model card**](MODEL_CARD.md)

![Model outputs for five part designs, each with two dimension edits](images/trained-designs.png)

## Results

Qwen3.5 4B with a LoRA adapter from Adaption AutoScientist. A case passes only if the first part and two edits pass.

| Test set | Base model | **Evo CAD** |
|---|---:|---:|
| Benchmark: new sizes of trained part designs | 0 of 10 | **10 of 10** |
| Variant set: part designs not in training | 0 of 10 | **1 of 10** |
| Development set (used to select the model) | 0 of 30 | **20 of 30** |

**The model works for trained part designs. It does not work reliably for new designs.** The [model card](MODEL_CARD.md) gives the limits.

![Expected parts and model outputs for five new part designs](images/new-designs.png)

## How it works

```mermaid
flowchart LR
    A[Part description] --> B[Qwen3.5 4B<br/>+ LoRA adapter]
    B --> C[CadQuery program]
    C --> D[Docker renderer<br/>no network]
    D --> E[Geometry checks<br/>original + 2 edits]
```

## Repeat the checks

No model is necessary. You need Python 3.12, Docker and about 30 minutes.

```bash
pip install -r requirements.txt
```

```bash
docker build --platform linux/amd64 --provenance=false -t evocad-bench:cadquery-2.7 cad-bench/
```

```bash
python reproduce.py
```

The program does these checks:

1. Correct programs pass the benchmark checker, and the checker rejects old edits.
2. The saved model answers give the saved scores again, stage by stage.
3. The generator makes our own training rows again, byte for byte.
4. The filter script makes the final training file again, byte for byte.

Check 4 starts from saved translations and build results. It does not translate the source again.

## Use the model

See the quick start in the [model card](MODEL_CARD.md#quick-start-apple-silicon-mlx). **The model writes Python code. Run it only in an isolated environment without network access.**

## Layout

| Path | Content |
|---|---|
| `cad-bench/` | Checker, request format, renderer and test cases |
| `cad-train-data/` | Generator and our own training rows |
| `external-data/` | Source rows, translations and final training file |
| `scripts/` | Translation, build checks, filters and adapter converter |
| `results/runs/` | Prompts, raw answers, settings and scores |
| `cad-plate-pilot/` | Plate builder that the checker imports |

## How we made the model

1. A script made 1,080 rows from templates for 9 part designs and checked each build.
2. We adapted 185 rows from a German dataset (CC BY 4.0) with translation, named dimensions, build checks and text filters.
3. We uploaded the file to Adaption and processed it with all recipes off.
4. AutoScientist trained a LoRA adapter (rank 32, 10 passes, no added rows).
5. We tested on a Mac with MLX. Model code ran only in Docker.

## Licences

Code and adapter: Apache 2.0 ([LICENSE](LICENSE)). Data: CC BY 4.0. See [NOTICE.md](NOTICE.md) for credit and sources.
