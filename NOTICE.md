# Sources, licences and open decisions

## Outside data (credit necessary)
Parts of `external-data/` are adapted from [CadQuery-Bauteilbeschreibungen-DE](https://huggingface.co/datasets/mc9901708/CadQuery-Bauteilbeschreibungen-DE) by `mc9901708`, revision `07509d62c4499fd6f8293d7c21dd3d8528c8bdf5`, licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- `selected.json` has selected source rows without a text change, and one added group name.
- `translations.jsonl` has machine translations into English (`qwen3:32b`).
- `results-*.json` and `dataset-v2/` have changed code with named dimensions, added coordinate sentences and filtered rows. `dataset-v2/upload-train.csv` also has our own 1,080 rows.

The source author says that AI services (DeepSeek and ChatGPT) helped to make the data. We did not examine the terms of these services.

## Base model
Qwen3.5 4B, Apache 2.0. This repository does not contain model weights.

## Software
CadQuery, MLX and mlx-lm have their own licences. This repository does not contain them.

## Licences of this project
- Code and adapter: Apache 2.0 (`LICENSE`).
- Our own training rows: CC BY 4.0.
- The repository includes the test cases. Thus they are not held back after publication.
