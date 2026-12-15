from __future__ import annotations

import unittest

import torch

from config import ModelConfig, ModelDims
from contracts import FlowParams, ScaleStats, WindowBatch
import experiments.transformer_dsf  # noqa: F401
from experiments.ec_clover.config import ECConfig
from experiments.pi_hsvp_dsf.network import PiHSVPDSFClover
from experiments.transformer_dsf.mixers import (
    HierReconcileTransformerMixer,
    compute_hierarchy_structure,
)
from experiments.transformer_dsf.network import TransformerPiHSVPDSFClover
from experiments.transformer_dsf.run import resolve_run_config
from model.distribution import sample_coherent
from model.encoders import ENCODERS


def _sample_hierarchy():
    # 1 root, 2 mid aggregates, 4 bottom series -> S is [7, 4]
    S = torch.tensor(
        [
            [1, 1, 1, 1],
            [1, 1, 0, 0],
            [0, 0, 1, 1],
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ],
        dtype=torch.float32,
    )
    return S


class TestTransformerDSF(unittest.TestCase):
    def test_hierarchy_structure_relations(self) -> None:
        S = _sample_hierarchy()
        depth, rel = compute_hierarchy_structure(S)
        self.assertEqual(tuple(depth.shape), (7,))
        self.assertEqual(tuple(rel.shape), (7, 7))
        # Root depth 0, mid depth 1, bottom depth 2
        self.assertEqual(depth.tolist(), [0, 1, 1, 2, 2, 2, 2])
        # Self on diagonal
        self.assertTrue(torch.all(rel.diag() == 0))
        # Root (0) is ancestor of bottom (3); bottom (3) is descendant of root (0)
        self.assertEqual(int(rel[0, 3]), 1)
        self.assertEqual(int(rel[3, 0]), 2)
        # Siblings (3, 4) share LCA depth 1 -> bucket 4 + 1 = 5
        self.assertEqual(int(rel[3, 4]), 5)
        # Cousins (3, 5) share LCA depth 0 -> bucket 4 + 0 = 4
        self.assertEqual(int(rel[3, 5]), 4)

    def test_mixer_identity_at_init_and_disabled(self) -> None:
        S = _sample_hierarchy()
        h = torch.randn(3, 7, 10)
        stats = ScaleStats(
            loc=torch.randn(3, 1, 4),
            scale=torch.rand(3, 1, 4) + 0.1,
        )
        mixer = HierReconcileTransformerMixer(
            n_hierarchy=7, n_bottom=4, channels=10, hidden_size=32, S=S
        )
        mixer.eval()
        out = mixer(h, stats)
        self.assertEqual(tuple(out.shape), (3, 4, 10))
        self.assertTrue(torch.allclose(out, h[:, -4:, :], atol=1e-6))

        disabled = HierReconcileTransformerMixer(
            n_hierarchy=7, n_bottom=4, channels=10, hidden_size=0, S=S
        )
        self.assertTrue(torch.equal(disabled(h, stats), h[:, -4:, :]))

    def test_temporal_transformer_identity_at_init(self) -> None:
        conv = ENCODERS.create("dilated_conv", in_channels=1, input_size=12, channels=10)
        trans = ENCODERS.create(
            "temporal_transformer", in_channels=1, input_size=12, channels=10
        )
        trans.conv.load_state_dict(conv.conv.state_dict())
        conv.eval()
        trans.eval()
        y = torch.randn(2, 7, 12)
        self.assertTrue(torch.allclose(trans(y), conv(y), atol=1e-6))

        # Long sequence (patch_len=4, non-multiple length 26)
        trans_long = ENCODERS.create(
            "temporal_transformer", in_channels=2, input_size=26, channels=10
        )
        out_long = trans_long(torch.randn(2, 7, 26), torch.randn(2, 7, 1, 26))
        self.assertEqual(tuple(out_long.shape), (2, 7, 10))

    def test_network_forward_and_coherence(self) -> None:
        torch.manual_seed(0)
        S = _sample_hierarchy()
        dims = ModelDims(h=4, input_size=8, n_stat_features=2, n_futr_features=1)
        cfg = ModelConfig(
            encoder="dilated_conv",
            mixer="hier_reconcile_transformer",
            cross_series_hidden=16,
            head="normalizing_flow",
        )
        ec_cfg = ECConfig.pi_hs_vp(rank=2)
        model = TransformerPiHSVPDSFClover(cfg, dims, S, ec_config=ec_cfg)
        batch = WindowBatch(
            insample_y=torch.randn(2, 8, 4),
            futr_exog=torch.randn(2, 1, 12, 4),
            stat_exog=torch.randn(4, 2),
            scale=ScaleStats(loc=torch.ones(2, 1, 4), scale=torch.ones(2, 1, 4)),
        )
        params = model(batch)
        self.assertIsInstance(params, FlowParams)
        self.assertEqual(tuple(params.mu.shape), (2, 4, 4))

        samples = sample_coherent(params, S, num_samples=16)
        # S @ bottom_clipped == hierarchy
        reconstructed = torch.einsum("ij,bhjn->bhin", S, samples.bottom.clamp_min(0.0))
        self.assertTrue(torch.allclose(samples.hierarchy, reconstructed, atol=1e-5))
        self.assertTrue(
            torch.allclose(
                samples.hierarchy,
                torch.einsum("ij,bhjn->bhin", S, samples.hierarchy[:, :, -4:, :]),
                atol=1e-5,
            )
        )

        # Verify gradient flows through all active transformer parameters
        loss = params.mu.sum() + params.sigma.sum() + params.F.sum()
        loss.backward()
        self.assertIsNotNone(model.mixer.out_proj.weight.grad)

    def test_resolve_run_config_variants(self) -> None:
        for variant in ("t0", "t1", "t1a", "t2", "t3"):
            cfg = resolve_run_config("labour", variant=variant)
            self.assertEqual(cfg.model.head, "normalizing_flow")
            if variant in ("t1", "t1a", "t3"):
                self.assertGreater(cfg.model.cross_series_hidden, 0)
        # Also ensure PiHSVPDSFClover import stays valid
        self.assertTrue(issubclass(TransformerPiHSVPDSFClover, PiHSVPDSFClover))


if __name__ == "__main__":
    unittest.main()
