import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class QuantizerStats:
    perplexity: torch.Tensor
    usage: torch.Tensor
    error: torch.Tensor


class VectorQuantizerEMA(nn.Module):
    def __init__(
        self,
        dim,
        codebook_size=256,
        beta=0.25,
        decay=0.99,
        eps=1e-5,
        warmup_ratio=0.0,
        diversity_loss_factor=0.0,
        diversity_temperature=1.0,
        hard_diversity_loss_factor=0.0,
        dead_code_threshold=0.0,
        dead_code_reset_interval=0,
    ):
        super().__init__()
        self.dim = dim
        self.codebook_size = codebook_size
        self.beta = beta
        self.decay = decay
        self.eps = eps
        self.warmup_ratio = warmup_ratio
        self.diversity_loss_factor = diversity_loss_factor
        self.diversity_temperature = diversity_temperature
        self.hard_diversity_loss_factor = hard_diversity_loss_factor
        self.dead_code_threshold = dead_code_threshold
        self.dead_code_reset_interval = dead_code_reset_interval

        embed = torch.randn(codebook_size, dim) / math.sqrt(dim)
        self.register_buffer("embedding", embed)
        self.register_buffer("ema_cluster_size", torch.zeros(codebook_size))
        self.register_buffer("ema_embedding", embed.clone())
        self.register_buffer("update_count", torch.zeros((), dtype=torch.long))

    def _warmup_alpha(self, step_ratio):
        if self.warmup_ratio <= 0 or step_ratio is None:
            return 1.0
        return min(1.0, max(0.0, float(step_ratio) / self.warmup_ratio))

    def _distributed(self):
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    def _all_reduce_sum(self, tensor):
        if self._distributed():
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return tensor

    def _reset_dead_codes(self, flat_x):
        if (
            self.dead_code_threshold <= 0
            or self.dead_code_reset_interval <= 0
            or self.codebook_size <= 1
            or flat_x.numel() == 0
        ):
            return
        if int(self.update_count.item()) % self.dead_code_reset_interval != 0:
            return

        dead_mask = self.ema_cluster_size < self.dead_code_threshold
        dead_count = int(dead_mask.sum().item())
        if dead_count == 0:
            return

        if self._distributed():
            replacement = torch.empty(dead_count, self.dim, device=flat_x.device, dtype=self.embedding.dtype)
            if dist.get_rank() == 0:
                sample_ids = torch.randint(0, flat_x.size(0), (dead_count,), device=flat_x.device)
                replacement.copy_(flat_x[sample_ids].to(self.embedding.dtype))
                replacement.add_(torch.randn_like(replacement) * (1.0 / math.sqrt(self.dim)))
            dist.broadcast(replacement, src=0)
        else:
            sample_ids = torch.randint(0, flat_x.size(0), (dead_count,), device=flat_x.device)
            replacement = flat_x[sample_ids].to(self.embedding.dtype)
            replacement = replacement + torch.randn_like(replacement) * (1.0 / math.sqrt(self.dim))

        self.embedding[dead_mask] = replacement
        self.ema_embedding[dead_mask] = replacement
        self.ema_cluster_size[dead_mask] = self.dead_code_threshold

    def forward(self, x, step_ratio=None, position_id=None):
        original_shape = x.shape
        original_dtype = x.dtype
        flat_x = x.reshape(-1, self.dim).float()
        embedding = self.embedding.float()

        distances = (
            flat_x.pow(2).sum(dim=1, keepdim=True)
            - 2 * flat_x @ embedding.t()
            + embedding.pow(2).sum(dim=1).unsqueeze(0)
        )
        code_ids = torch.argmin(distances, dim=1)
        encodings = F.one_hot(code_ids, self.codebook_size).type(flat_x.dtype)
        quantized = encodings @ embedding

        if self.training:
            with torch.no_grad():
                self.update_count.add_(1)
                cluster_size = encodings.sum(dim=0)
                embed_sum = encodings.t() @ flat_x
                self._all_reduce_sum(cluster_size)
                self._all_reduce_sum(embed_sum)

                self.ema_cluster_size.mul_(self.decay).add_(cluster_size, alpha=1 - self.decay)
                self.ema_embedding.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

                n = self.ema_cluster_size.sum()
                smoothed_size = (
                    (self.ema_cluster_size + self.eps)
                    / (n + self.codebook_size * self.eps)
                    * n
                )
                self.embedding.copy_(self.ema_embedding / smoothed_size.unsqueeze(1).clamp_min(self.eps))
                self._reset_dead_codes(flat_x)

        commitment_loss = self.beta * F.mse_loss(flat_x, quantized.detach())
        quantized_st = flat_x + (quantized - flat_x).detach()
        alpha = self._warmup_alpha(step_ratio)
        if alpha < 1.0:
            quantized_st = (1.0 - alpha) * flat_x + alpha * quantized_st

        avg_probs = encodings.mean(dim=0)
        entropy = -(avg_probs * (avg_probs + self.eps).log()).sum()
        perplexity = torch.exp(entropy)
        usage = (avg_probs > 0).float().mean()
        error = (flat_x.detach() - quantized.detach()).pow(2).sum(dim=1).sqrt().mean()
        if self.diversity_loss_factor > 0 and self.codebook_size > 1:
            soft_probs = F.softmax(-distances / max(self.diversity_temperature, self.eps), dim=1)
            avg_soft_probs = soft_probs.mean(dim=0)
            soft_entropy = -(avg_soft_probs * (avg_soft_probs + self.eps).log()).sum()
            max_entropy = math.log(self.codebook_size)
            diversity_loss = (1.0 - soft_entropy / max_entropy).clamp_min(0.0)
            commitment_loss = commitment_loss + self.diversity_loss_factor * diversity_loss.to(commitment_loss.dtype)
        if self.hard_diversity_loss_factor > 0 and self.codebook_size > 1:
            soft_probs = F.softmax(-distances / max(self.diversity_temperature, self.eps), dim=1)
            st_probs = encodings + soft_probs - soft_probs.detach()
            avg_st_probs = st_probs.mean(dim=0)
            st_entropy = -(avg_st_probs * (avg_st_probs + self.eps).log()).sum()
            max_entropy = math.log(self.codebook_size)
            hard_diversity_loss = (1.0 - st_entropy / max_entropy).clamp_min(0.0)
            commitment_loss = commitment_loss + self.hard_diversity_loss_factor * hard_diversity_loss.to(commitment_loss.dtype)

        quantized_st = quantized_st.reshape(original_shape).to(original_dtype)
        code_ids = code_ids.reshape(original_shape[:-1])
        stats = QuantizerStats(
            perplexity=perplexity.to(x.device),
            usage=usage.to(x.device),
            error=error.to(x.device),
        )
        return quantized_st, commitment_loss.to(original_dtype), code_ids, stats


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        dim,
        codebook_size=256,
        num_codebooks=2,
        beta=0.25,
        decay=0.99,
        eps=1e-5,
        warmup_ratio=0.0,
        diversity_loss_factor=0.0,
        diversity_temperature=1.0,
        hard_diversity_loss_factor=0.0,
        dead_code_threshold=0.0,
        dead_code_reset_interval=0,
    ):
        super().__init__()
        self.dim = dim
        self.num_codebooks = num_codebooks
        self.quantizers = nn.ModuleList(
            [
                VectorQuantizerEMA(
                    dim=dim,
                    codebook_size=codebook_size,
                    beta=beta,
                    decay=decay,
                    eps=eps,
                    warmup_ratio=0.0,
                    diversity_loss_factor=diversity_loss_factor,
                    diversity_temperature=diversity_temperature,
                    hard_diversity_loss_factor=hard_diversity_loss_factor,
                    dead_code_threshold=dead_code_threshold,
                    dead_code_reset_interval=dead_code_reset_interval,
                )
                for _ in range(num_codebooks)
            ]
        )
        self.warmup_ratio = warmup_ratio

    def _warmup_alpha(self, step_ratio):
        if self.warmup_ratio <= 0 or step_ratio is None:
            return 1.0
        return min(1.0, max(0.0, float(step_ratio) / self.warmup_ratio))

    def forward(self, x, step_ratio=None, position_id=None):
        residual = x
        quantized_sum = torch.zeros_like(x)
        losses = []
        code_ids = []
        perplexities = []
        usages = []

        for quantizer in self.quantizers:
            q, loss, ids, stats = quantizer(residual, step_ratio=None)
            quantized_sum = quantized_sum + q
            residual = residual - q.detach()
            losses.append(loss)
            code_ids.append(ids)
            perplexities.append(stats.perplexity)
            usages.append(stats.usage)

        alpha = self._warmup_alpha(step_ratio)
        if alpha < 1.0:
            quantized_sum = (1.0 - alpha) * x + alpha * quantized_sum

        vq_loss = torch.stack(losses).mean()
        stacked_code_ids = torch.stack(code_ids, dim=-1)
        error = (x.detach() - quantized_sum.detach()).pow(2).sum(dim=-1).sqrt().mean()
        stats = QuantizerStats(
            perplexity=torch.stack(perplexities).mean(),
            usage=torch.stack(usages).mean(),
            error=error,
        )
        return quantized_sum, vq_loss, stacked_code_ids, stats


class PositionwiseVectorQuantizer(nn.Module):
    def __init__(
        self,
        dim,
        codebook_size=256,
        num_positions=1,
        num_codebooks=1,
        beta=0.25,
        decay=0.99,
        eps=1e-5,
        warmup_ratio=0.0,
        diversity_loss_factor=0.0,
        diversity_temperature=1.0,
        hard_diversity_loss_factor=0.0,
        dead_code_threshold=0.0,
        dead_code_reset_interval=0,
    ):
        super().__init__()
        self.num_positions = num_positions
        self.quantizers = nn.ModuleList()
        for _ in range(num_positions):
            if num_codebooks == 1:
                self.quantizers.append(
                    VectorQuantizerEMA(
                        dim=dim,
                        codebook_size=codebook_size,
                        beta=beta,
                        decay=decay,
                        eps=eps,
                        warmup_ratio=warmup_ratio,
                        diversity_loss_factor=diversity_loss_factor,
                        diversity_temperature=diversity_temperature,
                        hard_diversity_loss_factor=hard_diversity_loss_factor,
                        dead_code_threshold=dead_code_threshold,
                        dead_code_reset_interval=dead_code_reset_interval,
                    )
                )
            else:
                self.quantizers.append(
                    ResidualVectorQuantizer(
                        dim=dim,
                        codebook_size=codebook_size,
                        num_codebooks=num_codebooks,
                        beta=beta,
                        decay=decay,
                        eps=eps,
                        warmup_ratio=warmup_ratio,
                        diversity_loss_factor=diversity_loss_factor,
                        diversity_temperature=diversity_temperature,
                        hard_diversity_loss_factor=hard_diversity_loss_factor,
                        dead_code_threshold=dead_code_threshold,
                        dead_code_reset_interval=dead_code_reset_interval,
                    )
                )

    def forward(self, x, step_ratio=None, position_id=None):
        if position_id is None:
            raise ValueError("PositionwiseVectorQuantizer requires position_id.")
        if position_id < 0 or position_id >= self.num_positions:
            raise ValueError(f"position_id={position_id} outside [0, {self.num_positions}).")
        return self.quantizers[position_id](x, step_ratio=step_ratio)


def build_latent_quantizer(config, dim):
    use_vq = bool(getattr(config, "use_vq", False))
    if not use_vq:
        return None

    vq_type = getattr(config, "vq_type", "ema")
    codebook_size = int(getattr(config, "vq_codebook_size", 256))
    num_codebooks = int(getattr(config, "vq_num_codebooks", 1))
    beta = float(getattr(config, "vq_beta", 0.25))
    decay = float(getattr(config, "vq_decay", 0.99))
    eps = float(getattr(config, "vq_eps", 1e-5))
    warmup_ratio = float(getattr(config, "vq_warmup_ratio", 0.0))
    diversity_loss_factor = float(getattr(config, "vq_diversity_loss_factor", 0.0))
    diversity_temperature = float(getattr(config, "vq_diversity_temperature", 1.0))
    hard_diversity_loss_factor = float(getattr(config, "vq_hard_diversity_loss_factor", 0.0))
    dead_code_threshold = float(getattr(config, "vq_dead_code_threshold", 0.0))
    dead_code_reset_interval = int(getattr(config, "vq_dead_code_reset_interval", 0))
    num_positions = int(getattr(config, "vq_num_positions", 0)) or int(getattr(config, "num_latent", 0)) + 1

    if vq_type in {"position", "positional", "positionwise"}:
        return PositionwiseVectorQuantizer(
            dim=dim,
            codebook_size=codebook_size,
            num_positions=num_positions,
            num_codebooks=num_codebooks,
            beta=beta,
            decay=decay,
            eps=eps,
            warmup_ratio=warmup_ratio,
            diversity_loss_factor=diversity_loss_factor,
            diversity_temperature=diversity_temperature,
            hard_diversity_loss_factor=hard_diversity_loss_factor,
            dead_code_threshold=dead_code_threshold,
            dead_code_reset_interval=dead_code_reset_interval,
        )

    if vq_type == "ema" and num_codebooks == 1:
        return VectorQuantizerEMA(
            dim=dim,
            codebook_size=codebook_size,
            beta=beta,
            decay=decay,
            eps=eps,
            warmup_ratio=warmup_ratio,
            diversity_loss_factor=diversity_loss_factor,
            diversity_temperature=diversity_temperature,
            hard_diversity_loss_factor=hard_diversity_loss_factor,
            dead_code_threshold=dead_code_threshold,
            dead_code_reset_interval=dead_code_reset_interval,
        )
    if vq_type in {"rvq", "residual"} or num_codebooks > 1:
        return ResidualVectorQuantizer(
            dim=dim,
            codebook_size=codebook_size,
            num_codebooks=num_codebooks,
            beta=beta,
            decay=decay,
            eps=eps,
            warmup_ratio=warmup_ratio,
            diversity_loss_factor=diversity_loss_factor,
            diversity_temperature=diversity_temperature,
            hard_diversity_loss_factor=hard_diversity_loss_factor,
            dead_code_threshold=dead_code_threshold,
            dead_code_reset_interval=dead_code_reset_interval,
        )
    raise ValueError(f"Unsupported vq_type={vq_type}")
