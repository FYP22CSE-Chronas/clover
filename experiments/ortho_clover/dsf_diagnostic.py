from __future__ import annotations

import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from config import ModelDims, TrainConfig
from contracts import TrainingBatch, WindowBatch
from experiments.ortho_clover.basis import HierarchyBasis, build_hierarchy_basis
from experiments.ortho_clover.bench import (
    _calibration_summary,
    _load_dataset_config,
    _sibling_correlation,
)
from experiments.ortho_clover.losses import subspace_energy_score
from experiments.ortho_clover.network import EPS, OrthoCLOVER, OrthoConfig
from experiments.ric_clover.joint_metrics import joint_scores
from model.distribution import (
    _dsf_transform,
    aggregate_targets,
    coherent_aggregate,
)
from model.network import CLOVER
from pipeline.batching import WindowBatcher, hist_feature_stats
from pipeline.runner import forecast_windows, prepare
from training.losses import crps
from training.metrics import scrps_by_level
from training.trainer import MASS_FLOOR, Trainer, seed_everything


@dataclass(frozen=True)
class OrthoDSFParams:
    """Exact Sklar Copula-Flow parameters: orthogonal unit factors + DSF marginals."""

    mu: Tensor  # [B, H, Nb]
    sigma: Tensor  # [B, H, Nb]
    F_unit: Tensor  # [B, H, Nb, Nb + K_sub] (unit-row-norm correlation factors)
    flow_w: Tensor  # [B, H, Nb, K_flow]
    flow_a: Tensor  # [B, H, Nb, K_flow]
    flow_b: Tensor  # [B, H, Nb, K_flow]


def _sample_ortho_dsf(
    params: OrthoDSFParams,
    S: Tensor,
    num_samples: int,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Return (bottom_clipped [B,H,Nb,N], hier [B,H,Na+Nb,N]) via Sklar DSF synthesis."""
    mu, sigma, f_unit = params.mu, params.sigma, params.F_unit
    lead, _, n_lat = f_unit.shape[:-2], f_unit.shape[-2], f_unit.shape[-1]
    kw = {"device": mu.device, "dtype": mu.dtype, "generator": generator}
    eps = torch.randn(*lead, n_lat, num_samples, **kw)
    g = torch.einsum("...bk,...kn->...bn", f_unit, eps)
    t = _dsf_transform(g, params.flow_w, params.flow_a, params.flow_b)
    bottom = mu.unsqueeze(-1) + sigma.unsqueeze(-1) * t
    hier = coherent_aggregate(S, bottom, clip=True)
    return torch.relu(bottom), hier


def _denorm_ortho_dsf(params: OrthoDSFParams, scale_stats) -> OrthoDSFParams:
    if scale_stats is None:
        return params
    return OrthoDSFParams(
        mu=params.mu * scale_stats.scale + scale_stats.loc,
        sigma=params.sigma * scale_stats.scale,
        F_unit=params.F_unit,  # correlation factors stay unit-row-norm
        flow_w=params.flow_w,
        flow_a=params.flow_a,
        flow_b=params.flow_b,
    )


class OrthoDSFCLOVER(OrthoCLOVER):
    """Unified Sklar Copula-Flow ORCHID: Pathway 1 DSF marginals + Pathway 2 Q copula."""

    def __init__(
        self,
        config,
        dims: ModelDims,
        S: Tensor | np.ndarray,
        basis: HierarchyBasis,
        ortho: OrthoConfig | None = None,
        col_scales: Tensor | np.ndarray | None = None,
        train_mode_std: Tensor | np.ndarray | None = None,
        coint_beta: Tensor | np.ndarray | None = None,
        n_flow_components: int = 8,
        a_floor: float = 0.1,
        shared_flow: bool = False,
    ) -> None:
        super().__init__(
            config,
            dims,
            S,
            basis=basis,
            ortho=ortho,
            col_scales=col_scales,
            train_mode_std=train_mode_std,
            coint_beta=coint_beta,
        )
        self.n_flow_components = n_flow_components
        self.a_floor = a_floor
        self.shared_flow = shared_flow
        # Inverse-softplus bias so softplus(a_bias) + a_floor == 1.0 (exact identity).
        a_init = math.log(math.expm1(max(1.0 - a_floor, 1e-4)))
        self._a_bias = float(a_init)

        if shared_flow:
            # Tiny shared per-horizon DSF warp: starts at exact identity T(g) = g.
            self.flow_w_raw = nn.Parameter(torch.zeros(dims.h, n_flow_components))
            self.flow_a_raw = nn.Parameter(
                torch.full((dims.h, n_flow_components), a_init)
            )
            self.flow_b_raw = nn.Parameter(torch.zeros(dims.h, n_flow_components))
            self.flow_proj: nn.Module | None = None
        else:
            # Per-(series, horizon) DSF warp from Pathway 1 decoder output, zero-init
            # around exact identity (a = 1.0, b = 0.0, uniform w).
            dec_dim = self.decoder.out_dim
            self.flow_proj = nn.Linear(dec_dim, 3 * n_flow_components)
            nn.init.zeros_(self.flow_proj.weight)
            nn.init.zeros_(self.flow_proj.bias)

    def _pathway1_with_decoder(self, batch: WindowBatch):
        b, _, n_bottom = batch.insample_y.shape
        y_hier = torch.einsum("ij,bjl->bil", self.S, batch.insample_y.permute(0, 2, 1))
        h_enc = self.encoder(y_hier, self._hist_channels(batch, b))
        h_hist = (
            self.mixer(h_enc, batch.scale)
            if self._mixer_takes_stats
            else self.mixer(h_enc)
        )
        parts = [h_hist]
        if self.static_mlp is not None and batch.stat_exog is not None:
            static = self.static_mlp(batch.stat_exog)
            if static.dim() == 2:
                static = static.unsqueeze(0).expand(b, -1, -1)
            parts.append(static)
        futr_h = self._futr_horizon(batch)
        if self.future_mlp is not None and futr_h is not None:
            parts.append(self.future_mlp(futr_h.reshape(b, n_bottom, -1)))
        context = torch.cat(parts, dim=-1)
        dec_out = self.decoder(context, futr_h)  # [B, Nb, H, D_dec]
        base_params = self._structure(self.head(dec_out), batch)
        return base_params, dec_out

    def forward(self, batch: WindowBatch) -> OrthoDSFParams:  # type: ignore[override]
        base_params, dec_out = self._pathway1_with_decoder(batch)
        sigma_tot = torch.sqrt(
            (base_params.sigma**2) + (base_params.F**2).sum(dim=-1) + EPS**2
        )
        f_unit = self._correlation_factors(batch)

        b_sz, h_len, n_b = base_params.mu.shape
        k = self.n_flow_components
        if self.shared_flow:
            w = torch.softmax(self.flow_w_raw, dim=-1)[None, :, None, :].expand(
                b_sz, h_len, n_b, k
            )
            a = (F.softplus(self.flow_a_raw) + self.a_floor)[None, :, None, :].expand(
                b_sz, h_len, n_b, k
            )
            b_shift = self.flow_b_raw[None, :, None, :].expand(b_sz, h_len, n_b, k)
        else:
            assert self.flow_proj is not None
            raw = self.flow_proj(dec_out).permute(0, 2, 1, 3)  # [B, H, Nb, 3K]
            w = torch.softmax(raw[..., :k], dim=-1)
            a = F.softplus(raw[..., k : 2 * k] + self._a_bias) + self.a_floor
            b_shift = raw[..., 2 * k :]

        return OrthoDSFParams(
            mu=base_params.mu,
            sigma=sigma_tot,
            F_unit=f_unit,
            flow_w=w,
            flow_a=a,
            flow_b=b_shift,
        )


class OrthoDSFTrainer(Trainer):
    """Trains OrthoDSFCLOVER on HCRPS + lambda * ES_s; validates on pure sCRPS."""

    def __init__(
        self,
        model: OrthoDSFCLOVER,
        config: TrainConfig,
        Q: Tensor,
        col_scales: Tensor,
        energy_weight: float = 0.25,
        device: str = "cpu",
        verbose: bool = False,
    ) -> None:
        super().__init__(model, config, device=device, verbose=verbose)
        self.Q = Q.to(device=self.device, dtype=torch.float32)
        self.col_scales = col_scales.to(device=self.device, dtype=torch.float32)
        self.energy_weight = float(energy_weight)

    def window_losses(
        self, batch: TrainingBatch, num_samples: int
    ) -> tuple[Tensor, Tensor]:
        params = self.model(batch.windows)
        raw = _denorm_ortho_dsf(params, batch.scale)
        bottom_clip, hier_samples = _sample_ortho_dsf(raw, self.model.S, num_samples)
        target_hier = aggregate_targets(self.model.S, batch.target_bottom)

        per = crps(target_hier, hier_samples, reduction="none")
        b = target_hier.shape[0]
        own_mass = target_hier.abs().reshape(b, -1).sum(-1).detach().clamp_min(MASS_FLOOR)

        if self.config.loss_weighting == "per_series":
            mass = target_hier.abs().sum(dim=(0, 1)).detach().clamp_min(MASS_FLOOR)
            shares = (per / mass).reshape(b, -1).sum(-1)
        else:
            raw_sum = per.reshape(b, -1).sum(-1)
            shares = raw_sum
            if self.config.normalize_loss:
                shares = raw_sum / target_hier.abs().sum().detach().clamp_min(MASS_FLOOR)

        if self.energy_weight > 0.0:
            insample_raw = batch.windows.insample_y * batch.scale.scale + batch.scale.loc
            es = subspace_energy_score(
                batch.target_bottom,
                bottom_clip,
                self.Q,
                insample_raw,
                col_scales=self.col_scales,
            )
            shares = shares + self.energy_weight * (es.mean(dim=-1) / float(b))

        priority = per.detach().reshape(b, -1).sum(-1) / own_mass
        return shares, priority

    @torch.no_grad()
    def validation_scrps(self, val: WindowBatcher, num_samples: int) -> float:
        self.model.eval()
        numerator = 0.0
        denominator = 0.0
        for i in range(val.n_windows):
            batch = val.batch([i])
            raw = _denorm_ortho_dsf(self.model(batch.windows), batch.scale)
            _, hier = _sample_ortho_dsf(raw, self.model.S, num_samples)
            target = aggregate_targets(self.model.S, batch.target_bottom)
            numerator += self.objective(target, hier, reduction="none").sum().item()
            denominator += target.abs().sum().item()
        return numerator / max(denominator, MASS_FLOOR)


@torch.no_grad()
def _forecast_ortho_dsf(
    model: OrthoDSFCLOVER, batcher: WindowBatcher, num_samples: int
) -> np.ndarray:
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(0)
    chunks = []
    for idx in range(batcher.n_windows):
        batch = batcher.batch([idx])
        raw = _denorm_ortho_dsf(model(batch.windows), batch.scale)
        _, hier = _sample_ortho_dsf(raw, model.S, num_samples, generator=gen)
        chunks.append(hier[0].permute(1, 0, 2).cpu().numpy())
    return np.concatenate(chunks, axis=1)


def _run_one(dataset: str, variant: str, seed: int) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=True)
    t0 = time.perf_counter()
    cfg = _load_dataset_config(dataset, origins=None, overrides=[])
    if variant == "base_dsf":
        cfg = replace(cfg, model=replace(cfg.model, head="normalizing_flow"))
    ds, features, split = prepare(cfg)
    dims = ModelDims(
        h=cfg.data.h,
        input_size=cfg.data.input_size,
        n_stat_features=features.n_static,
        n_futr_features=features.n_future,
        n_hist_features=features.n_hist,
    )
    hist_stats = hist_feature_stats(features, split.train_end)

    def make_b(wins):
        return WindowBatcher(
            wins,
            features,
            input_size=cfg.data.input_size,
            h=cfg.data.h,
            scaler=cfg.train.scaler,
            device="cpu",
            hist_stats=hist_stats,
        )

    train_b, val_b, test_b = (
        make_b(split.train),
        make_b(split.val),
        make_b(split.test),
    )
    seed_everything(seed)

    if variant in ("base", "base_dsf"):
        model = CLOVER(cfg.model, dims, ds.S, coint_beta=features.coint_beta)
        Trainer(model, cfg.train, device="cpu", verbose=False).fit(train_b, val_b)
        samples = forecast_windows(
            model, test_b, cfg.eval.num_samples, cfg.eval, ds.level_slices
        )
    else:
        train_bottom = ds.bottom[: split.train_end].astype(np.float64)
        col_scales = np.maximum(np.abs(train_bottom).mean(axis=0), 1e-6)
        basis = build_hierarchy_basis(
            ds.S, level_slices=ds.level_slices, col_scales=col_scales
        )
        q_t, _ = basis.to_torch(dtype=torch.float32)
        col_scales_t = torch.as_tensor(col_scales, dtype=torch.float32)
        train_mode_std = np.maximum(
            np.diff((train_bottom / col_scales[None, :]) @ basis.Q, axis=0).std(axis=0),
            1e-4,
        )
        ortho_cfg = OrthoConfig(subspace_factors=8, energy_weight=0.25)
        if variant == "ortho":
            from experiments.ortho_clover.losses import OrthoTrainer

            model = OrthoCLOVER(
                cfg.model,
                dims,
                ds.S,
                basis=basis,
                ortho=ortho_cfg,
                col_scales=col_scales,
                train_mode_std=train_mode_std,
                coint_beta=features.coint_beta,
            )
            OrthoTrainer(
                model,
                cfg.train,
                Q=q_t,
                col_scales=col_scales_t,
                energy_weight=0.25,
                device="cpu",
                verbose=False,
            ).fit(train_b, val_b)
            samples = forecast_windows(
                model, test_b, cfg.eval.num_samples, cfg.eval, ds.level_slices
            )
        else:
            shared = variant == "ortho_dsf_shared"
            model = OrthoDSFCLOVER(
                cfg.model,
                dims,
                ds.S,
                basis=basis,
                ortho=ortho_cfg,
                col_scales=col_scales,
                train_mode_std=train_mode_std,
                coint_beta=features.coint_beta,
                n_flow_components=8,
                a_floor=0.1,
                shared_flow=shared,
            )
            OrthoDSFTrainer(
                model,
                cfg.train,
                Q=q_t,
                col_scales=col_scales_t,
                energy_weight=0.25,
                device="cpu",
                verbose=False,
            ).fit(train_b, val_b)
            samples = _forecast_ortho_dsf(model, test_b, cfg.eval.num_samples)

    y_true = np.concatenate(
        [ds.values[w.t : w.t + cfg.data.h] for w in split.test]
    ).T.astype(np.float64)
    sc = scrps_by_level(
        y_true,
        samples,
        ds.level_slices,
        estimator=cfg.eval.estimator,
        quantile_step=cfg.eval.quantile_step,
    )
    train_scale = np.abs(ds.bottom[: split.train_end]).mean(axis=0)
    js = joint_scores(samples, y_true, ds.n_bottom, train_scale)
    cal = _calibration_summary(samples, y_true, ds.level_slices)
    sib = _sibling_correlation(samples, ds.S)
    n_params = sum(p.numel() for p in model.parameters())
    return {
        "dataset": dataset,
        "variant": variant,
        "seed": seed,
        "n_params": n_params,
        "scrps": sc,
        "energy": float(js["energy"]),
        "variogram": float(js["variogram"]),
        "sibling_corr": float(sib),
        "calibration": cal,
        "seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    out_path = Path("experiments/ortho_clover/results/dsf_diagnostic.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    datasets = ["labour", "prison", "tourism_small", "traffic", "wiki2"]
    variants = ["base", "base_dsf", "ortho", "ortho_dsf_shared", "ortho_dsf_per"]
    seeds = [0, 1, 2]

    done: set[tuple[str, str, int]] = set()
    rows: list[dict] = []
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append(r)
                done.add((r["dataset"], r["variant"], r["seed"]))

    jobs = [
        (ds, v, s)
        for ds in datasets
        for v in variants
        for s in seeds
        if (ds, v, s) not in done
    ]
    print(f"Running {len(jobs)} jobs (already done: {len(done)})...")
    if jobs:
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(_run_one, ds, v, s): (ds, v, s) for ds, v, s in jobs}
            for fut in as_completed(futs):
                rec = fut.result()
                rows.append(rec)
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                print(
                    f"  done {rec['dataset']:13s} {rec['variant']:17s} s={rec['seed']} "
                    f"sCRPS={rec['scrps']['Overall']:.5f} ES={rec['energy']:.3f} "
                    f"sib={rec['sibling_corr']:+.3f} ({rec['seconds']}s)",
                    flush=True,
                )

    print("\n=== SUMMARY (3-seed mean) ===")
    print(
        f"{'Dataset':14s} {'Variant':17s} {'Params':>7s} {'sCRPS':>9s} "
        f"{'Energy':>8s} {'Vario':>9s} {'SibCorr':>8s} {'Top80':>6s} {'Bot80':>6s}"
    )
    for ds in datasets:
        for v in variants:
            sub = [r for r in rows if r["dataset"] == ds and r["variant"] == v]
            if not sub:
                continue
            sc = np.mean([r["scrps"]["Overall"] for r in sub])
            es = np.mean([r["energy"] for r in sub])
            va = np.mean([r["variogram"] for r in sub])
            sb = np.mean([r["sibling_corr"] for r in sub])
            tk = list(sub[0]["calibration"].keys())[0]
            bk = list(sub[0]["calibration"].keys())[-1]
            t80 = np.mean([r["calibration"][tk]["cov80"] for r in sub])
            b80 = np.mean([r["calibration"][bk]["cov80"] for r in sub])
            print(
                f"{ds:14s} {v:17s} {sub[0]['n_params']:7d} {sc:9.5f} "
                f"{es:8.3f} {va:9.2f} {sb:+8.3f} {t80:6.3f} {b80:6.3f}"
            )
        print("-" * 88)


if __name__ == "__main__":
    main()
