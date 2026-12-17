# Q-Latent

[![arXiv](https://img.shields.io/badge/arXiv-2612.26220-b31b1b.svg)](https://arxiv.org/abs/2612.26220)

Official implementation workspace for [AAAI2027] [**Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity**](https://arxiv.org/abs/2612.26220). Q-Latent studies whether continuous latent reasoning actually needs a high-dimensional continuous channel by inserting a learned vector-quantized bottleneck into CODI- and Coconut-style latent paths.

The public release contains the shared quantizer, Q-CODI, Q-Coconut, their SIM-CoT variants, portable launch scripts, and lightweight tests. Datasets, pretrained weights, checkpoints, caches, and credentials are intentionally not included.

> Repository status: research code release. The quantizer core is covered by CPU tests; full experiment reproduction requires the documented datasets, checkpoints, and CUDA hardware. Pretrained Checkpoints are at https://huggingface.co/zz1358m/Rethinking-Latent-Save

## Method overview

| CODI | Coconut |
|:---:|:---:|
| <img src="assets/CODI.png" alt="CODI" width="100%"> | <img src="assets/Coconut.png" alt="Coconut" width="100%"> |
| **CODI** distills an explicit textual reasoning trajectory into a short sequence of continuous latent tokens. | **Coconut** recurrently feeds continuous hidden states back into the language model as latent thoughts. |
| Q-CODI (Ours) | Q-Coconut (Ours) |
| <img src="assets/Q-CODI.png" alt="Q-CODI (Ours)" width="100%"> | <img src="assets/Q-Coconut.png" alt="Q-Coconut (Ours)" width="100%"> |
| **Q-CODI (Ours)** quantizes each student latent state before it is passed to the next latent step. | **Q-Coconut (Ours)** quantizes each recurrent latent thought before it is re-injected into the model. |

Both quantized methods keep the baseline objectives and answer decoders. The intervention is therefore localized to the latent communication channel.

## Repository layout

```text
Q-Latent/
├── common/                 # EMA VQ, residual VQ, and position-wise VQ
├── CODI/                   # Q-CODI and Q-SIM-CODI training/evaluation
├── Coconut/                # Q-Coconut and Q-SIM-Coconut training/evaluation
├── data/                   # Required schemas; datasets are not committed
├── docs/                   # Reproduction notes and VQ controls
├── tests/                  # CPU-only quantizer tests
└── assets/                 # Method diagrams
```

## Installation

Python 3.10 or 3.11 is recommended. Full training requires one or more CUDA GPUs; the quantizer unit tests run on CPU.

```bash
git clone https://github.com/zz1358m/Q-Latent-Reasoning.git
cd Q-Latent-Reasoning
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Install the PyTorch build matching your CUDA driver when the default wheel is unsuitable.

## Data

Place locally prepared JSON files under `data/`. At minimum, the GSM8K experiments expect:

- `train_gsm8k_aug_codi.json` for CODI-family training;
- `train_gsm8k_aug_coconut.json` for Coconut-family training;
- `gsm8k.json` for evaluation.

See [data/README.md](data/README.md) for schemas and optional evaluation filenames. The `.gitignore` prevents accidental commits of local datasets.

## Q-CODI

The default script reproduces the GPT-2, six-latent-token setup and exposes the codebook size through `K`.

```bash
K=64 MODEL_ID=gpt2 DATA_DIR=./data bash CODI/scripts/train_qcodi.sh
```

For the SIM-CoT auxiliary-decoder variant:

```bash
K=64 MODEL_ID=gpt2 DATA_DIR=./data bash CODI/scripts/train_qsimcodi.sh
```

Evaluate a saved checkpoint:

```bash
CKPT_DIR=./outputs/qcodi-k64 \
MODEL_ID=gpt2 DATA_DIR=./data \
bash CODI/scripts/eval_qcodi.sh
```

## Q-Coconut

Coconut uses staged training. First train the explicit CoT initialization, then give the produced checkpoint file to Q-Coconut:

```bash
MODEL_ID=gpt2 DATA_DIR=./data bash Coconut/scripts/train_cot.sh

K=64 MODEL_ID=gpt2 DATA_DIR=./data \
LOAD_MODEL_PATH=./outputs/gsm-cot/checkpoint_20 \
bash Coconut/scripts/train_qcoconut.sh
```

For the supervised implicit variant, initialize from a Coconut checkpoint:

```bash
K=64 MODEL_ID=gpt2 DATA_DIR=./data \
LOAD_MODEL_PATH=./outputs/gsm-coconut_qk64/checkpoint_24 \
bash Coconut/scripts/train_qsimcoconut.sh
```

Checkpoint numbers depend on the training run. Scripts fail early when a required initialization checkpoint is missing.

## Quantizer controls

The common implementation supports shared EMA VQ (`ema`), residual VQ (`rvq`), and per-latent-position VQ (`positionwise`). Important settings are `K`, `VQ_TYPE`, `VQ_NUM_CODEBOOKS`, `VQ_NUM_POSITIONS`, and `VQ_WARMUP_RATIO`. Training logs include VQ loss, perplexity, active-code usage, and quantization error. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the full mapping.

## Citation

```bibtex
@misc{zheng2026rethinkinglatentreasoningmethods,
      title={Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity},
      author={Zhi Zheng and Wei Liu and Wee Sun Lee},
      year={2026},
      eprint={2612.26220},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.26220},
}
```

## Acknowledgements and license

This code builds on [SIM-CoT](https://github.com/InternLM/SIM-CoT), [CODI](https://github.com/zhenyi4/codi), and [Coconut](https://github.com/facebookresearch/coconut). See [NOTICE](NOTICE) for attribution. Repository additions are released under Apache License 2.0; Coconut-derived files retain the MIT license in [Coconut/LICENSE](Coconut/LICENSE).
