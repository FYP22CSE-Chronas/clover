"""`data.origin_offset`: rolling-origin evaluation moves every split back together."""

from __future__ import annotations

import pytest

from config import load_config
from pipeline.runner import prepare


@pytest.mark.parametrize("offset", [0, 12, 24])
def test_last_h_split_moves_back_by_the_offset(offset: int) -> None:
    base_ds, _, base = prepare(load_config("labour"))
    ds, _, split = prepare(
        load_config("labour", overrides=[f"data.origin_offset={offset}"])
    )
    assert ds.n_steps == base_ds.n_steps - offset
    assert split.test[0].t == base.test[0].t - offset
    assert split.val[0].t == base.val[0].t - offset
    # nothing at or after the new test origin is trained on
    assert max(w.t + len(w.target) for w in split.train) <= split.val[0].t


def test_block_split_shrinks_validation_and_keeps_training() -> None:
    _, _, base = prepare(load_config("traffic"))
    _, _, split = prepare(load_config("traffic", overrides=["data.origin_offset=14"]))
    assert len(split.train) == len(base.train)
    assert len(split.val) == len(base.val) - 14
    assert split.test[0].t == base.test[0].t - 14


def test_offset_that_empties_validation_is_rejected() -> None:
    with pytest.raises(ValueError, match="leaves no validation rows"):
        prepare(load_config("traffic", overrides=["data.origin_offset=120"]))


def test_negative_offset_is_rejected() -> None:
    with pytest.raises(ValueError, match="origin_offset"):
        load_config("labour", overrides=["data.origin_offset=-1"])
