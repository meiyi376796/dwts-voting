"""Shared fixtures for the test suite."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from dwts_voting.filter import infer
from dwts_voting.paths import RAW_DATA
from dwts_voting.preprocess import load_raw, preprocess

_RAW = load_raw(RAW_DATA)
_RAW_SNAPSHOT = _RAW.copy(deep=True)


def raw() -> pd.DataFrame:
    return _RAW


def raw_snapshot() -> pd.DataFrame:
    return _RAW_SNAPSHOT


@lru_cache(maxsize=1)
def processed():
    return preprocess(_RAW)


@lru_cache(maxsize=1)
def inference_small():
    data = processed()
    return infer(
        data.panel,
        data.events,
        beta=0.6,
        rho=0.5,
        kappa=50,
        draws=3000,
        seed=13,
        keep_prior=500,
        keep_posterior=500,
        seasons=(3, 8),
    )


@lru_cache(maxsize=1)
def inference_factor():
    data = processed()
    return infer(
        data.panel,
        data.events,
        beta=0.6,
        rho=0.5,
        kappa=50,
        draws=3000,
        seed=7,
        keep_prior=500,
        keep_posterior=500,
        seasons=(3, 12),
    )


@lru_cache(maxsize=1)
def inference_full():
    data = processed()
    return infer(
        data.panel,
        data.events,
        beta=0.6,
        rho=0.5,
        kappa=50,
        draws=4000,
        seed=17,
        keep_prior=800,
        keep_posterior=800,
    )
