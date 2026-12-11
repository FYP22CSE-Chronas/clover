from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from torch import Tensor

from config import ModelConfig, ModelDims
from contracts import FactorParams, FlowParams, WindowBatch
from experiments.ec_clover.config import ECConfig
from experiments.ec_clover.network import CloverWithErrorCorrection


class PiHSVPDSFClover(CloverWithErrorCorrection):
    """CLOVER combining the Pi = -L L^T branch, HS-VP factor mixer, and DSF head."""

    def __init__(
        self,
        config: ModelConfig,
        dims: ModelDims,
        S: Tensor | np.ndarray,
        ec_config: ECConfig | None = None,
        beta_init: Tensor | np.ndarray | None = None,
    ) -> None:
        head_name = config.head if config.head != "factor_model" else "normalizing_flow"
        flow_model_config = replace(config, head=head_name)
        resolved_ec = ec_config or ECConfig.pi_hs_vp()
        super().__init__(
            flow_model_config,
            dims,
            S,
            ec_config=resolved_ec,
            beta_init=beta_init,
        )

    def forward(self, batch: WindowBatch) -> FlowParams:
        """Run backbone + Pi branch, then apply HS-VP factor mixing onto FlowParams."""
        params = super().forward(batch)
        # CloverWithErrorCorrection.forward skips factor_refiner unless params is
        # FactorParams; refine F via a temporary FactorParams so flow_w/a/b survive.
        if self.factor_refiner is not None and not isinstance(params, FactorParams):
            refined = self.factor_refiner(
                FactorParams(mu=params.mu, sigma=params.sigma, F=params.F),
                batch.insample_y,
            )
            params = replace(params, F=refined.F)
        return params
