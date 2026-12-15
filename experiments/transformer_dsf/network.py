from __future__ import annotations

from dataclasses import replace

import torch

from contracts import FactorParams, FlowParams, WindowBatch
from experiments.pi_hsvp_dsf.network import PiHSVPDSFClover
from model.network import CLOVER


class TransformerPiHSVPDSFClover(PiHSVPDSFClover):
    """Pi-HSVP-DSF with scale-aware mixer forwarding for transformer mixers.

    `CloverWithErrorCorrection.forward` calls `self.mixer(h)` without `batch.scale`.
    This subclass forwards `batch.scale` whenever `self._mixer_takes_stats` is True
    so hierarchy transformer mixers receive per-window magnitude features, while
    preserving the Pi = -L L^T EC branch, HS-VP factor refiner, and DSF head.
    """

    def forward(self, batch: WindowBatch) -> FlowParams:
        if self.ec_branch is None or self.fusion is None:
            params = CLOVER.forward(self, batch)
        else:
            b, _, n_bottom = batch.insample_y.shape
            if n_bottom != self.n_bottom:
                raise ValueError(
                    f"insample_y has {n_bottom} series but S expects {self.n_bottom}"
                )

            y_hier = self._hierarchy_history(batch)
            h_enc = self.encoder(y_hier, self._hist_channels(batch, b))
            h_hist = (
                self.mixer(h_enc, batch.scale)
                if self._mixer_takes_stats
                else self.mixer(h_enc)
            )
            h_hist = self.fusion(h_hist, self.ec_branch(batch.insample_y, batch.scale))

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
            params = self.head(self.decoder(context, futr_h))

        if self.factor_refiner is not None and not isinstance(params, FactorParams):
            refined = self.factor_refiner(
                FactorParams(mu=params.mu, sigma=params.sigma, F=params.F),
                batch.insample_y,
            )
            params = replace(params, F=refined.F)
        return params
