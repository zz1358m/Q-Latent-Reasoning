import unittest
from types import SimpleNamespace

import torch

from common.latent_quantizer import (
    PositionwiseVectorQuantizer,
    ResidualVectorQuantizer,
    VectorQuantizerEMA,
    build_latent_quantizer,
)


class LatentQuantizerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_disabled_builder_returns_none(self):
        config = SimpleNamespace(use_vq=False)
        self.assertIsNone(build_latent_quantizer(config, dim=8))

    def test_ema_preserves_shape_and_gradient(self):
        quantizer = VectorQuantizerEMA(dim=8, codebook_size=4)
        x = torch.randn(2, 3, 8, requires_grad=True)
        quantized, loss, code_ids, stats = quantizer(x)

        self.assertEqual(quantized.shape, x.shape)
        self.assertEqual(code_ids.shape, x.shape[:-1])
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(float(stats.usage), 0.0)
        self.assertLessEqual(float(stats.usage), 1.0)

        (quantized.mean() + loss).backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_residual_vq_returns_one_id_per_codebook(self):
        quantizer = ResidualVectorQuantizer(dim=6, codebook_size=4, num_codebooks=2)
        x = torch.randn(2, 6)
        quantized, loss, code_ids, _ = quantizer(x)

        self.assertEqual(quantized.shape, x.shape)
        self.assertEqual(code_ids.shape, (2, 2))
        self.assertTrue(torch.isfinite(loss))

    def test_positionwise_builder_routes_by_position(self):
        config = SimpleNamespace(
            use_vq=True,
            vq_type="positionwise",
            vq_codebook_size=4,
            vq_num_positions=3,
            vq_num_codebooks=1,
        )
        quantizer = build_latent_quantizer(config, dim=5)
        self.assertIsInstance(quantizer, PositionwiseVectorQuantizer)

        x = torch.randn(2, 5)
        quantized, _, code_ids, _ = quantizer(x, position_id=2)
        self.assertEqual(quantized.shape, x.shape)
        self.assertEqual(code_ids.shape, (2,))

        with self.assertRaises(ValueError):
            quantizer(x, position_id=3)


if __name__ == "__main__":
    unittest.main()
