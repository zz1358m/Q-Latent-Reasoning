# Reproducibility notes

## Method-to-entry-point mapping

| Method | Entry point | Quantized path | Initialization |
|---|---|---|---|
| CODI | `CODI/train.py` | disabled | pretrained LM |
| Q-CODI | `CODI/scripts/train_qcodi.sh` | student latent rollout | pretrained LM |
| Q-SIM-CODI | `CODI/scripts/train_qsimcodi.sh` | supervised student latent rollout | pretrained LM |
| Coconut | `Coconut/run.py args/gsm_coconut.yaml` | disabled | CoT checkpoint |
| Q-Coconut | `Coconut/scripts/train_qcoconut.sh` | recurrent latent thoughts | CoT checkpoint |
| Q-SIM-Coconut | `Coconut/scripts/train_qsimcoconut.sh` | supervised recurrent latent thoughts | Coconut checkpoint |

## Shared VQ options

| Environment variable | CODI argument | Meaning |
|---|---|---|
| `K` | `--vq_codebook_size` | Entries per codebook |
| `VQ_TYPE` | `--vq_type` | `ema`, `rvq`, or `positionwise` |
| `VQ_NUM_CODEBOOKS` | `--vq_num_codebooks` | Residual codebook count |
| `VQ_NUM_POSITIONS` | `--vq_num_positions` | Number of position-specific codebooks |
| `VQ_WARMUP_RATIO` | `--vq_warmup_ratio` | Fraction of training used to interpolate from continuous to quantized states |

For CODI, `positionwise` is normalized to the CLI value `position`. With `VQ_NUM_POSITIONS=0`, the model derives the count from the latent rollout length. Coconut derives it from `max_latent_stage × c_thought`.

## Logged diagnostics

- `vq_loss`: commitment and optional diversity penalties;
- `vq_perplexity`: effective number of selected code entries;
- `vq_usage`: fraction of entries active in the current batch;
- `vq_error`: mean Euclidean reconstruction error;
- position-specific versions of the above for Q-CODI when position-wise VQ is enabled.

Report the model revision, dataset version, random seed, number of latent slots, quantizer type, codebook size, residual depth, warmup, and precision. GPU kernels and distributed world size can affect exact floating-point reproducibility.
