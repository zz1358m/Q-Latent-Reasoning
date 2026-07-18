# Data preparation

Datasets are deliberately excluded from this repository. Put local JSON files in this directory; launch scripts set `DATA_DIR` to this location by default.

## Training schemas

CODI-family training uses one object per example with a single compact reasoning string:

```json
[
  {
    "question": "What is 12 plus 7?",
    "cot": "<<12+7=19>>",
    "answer": "19"
  }
]
```

Save this form as `train_gsm8k_aug_codi.json`.

Coconut-family training represents the trajectory as a list of steps:

```json
[
  {
    "question": "What is 12 plus 7?",
    "steps": ["<<12+7=19>>"],
    "answer": "19"
  }
]
```

Save this form as `train_gsm8k_aug_coconut.json`.

## Evaluation schema

Evaluation files use the Coconut-style schema (`question`, `steps`, `answer`). The code recognizes these filenames:

| `data_name` | Filename |
|---|---|
| `gsm8k` | `gsm8k.json` |
| `gsm-hard` | `gsm-hard.json` |
| `multi-arith` | `MultiArith.json` |
| `svamp` | `SVAMP.json` |
| `aime2024` | `aime2024.json` |
| `amc23` | `amc23.json` |
| `math500` | `math500.json` |
| `commonsense` | `commonsenseqa_test.json` |
| `prontoqa` | `prontoqa_test.json` |
| `prosqa` | `prosqa_test.json` |

You may bypass the filename mapping for CODI evaluation with `--eval_file /path/to/file.json`.

Obtain each dataset from its official distribution or the relevant upstream repository and comply with its license. Never commit API keys, generated private data, or model checkpoints.
