"""Salience 검증 — 정규화 후 공간에서의 Matrix Profile parity (SPEC §1.1, §5.3).

stumpy 등 외부 의존 없이 순수 numpy 완전탐색으로 계산한다 (L=512 규모에서 충분하며
JIT 비결정성이 없다). 값은 stumpy.stump 와 수치적으로 일치한다.
"""
from __future__ import annotations

import numpy as np

from . import config


def matrix_profile(x: np.ndarray, m: int) -> np.ndarray:
    n = len(x) - m + 1
    if n <= 2:
        raise ValueError("subsequence length too large")
    S = np.lib.stride_tricks.sliding_window_view(x, m)
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    Z = (S - mu) / np.maximum(sd, 1e-9)
    corr = (Z @ Z.T) / m
    d2 = np.maximum(2.0 * m * (1.0 - corr), 0.0)
    idx = np.arange(n)
    excl = max(1, m // config.MP_EXCL_DIV)
    d2[np.abs(idx[:, None] - idx[None, :]) < excl] = np.inf
    return np.sqrt(d2.min(axis=1))


def span_score(mp: np.ndarray, s: int, e: int, m: int) -> float:
    """span [s,e] 와 겹치는 부분열들의 MP 최댓값 = 해당 구간의 discord 강도."""
    lo = max(0, s - m + 1)
    hi = min(len(mp) - 1, e)
    if hi < lo:
        hi = lo
    return float(np.max(mp[lo:hi + 1]))


def parity(x_norm: np.ndarray, m: int, span_a, span_d):
    """두 이탈 구간의 MP 강도 비 (min/max) 와 원 점수."""
    mp = matrix_profile(x_norm, m)
    sa = span_score(mp, span_a[0], span_a[1], m)
    sd = span_score(mp, span_d[0], span_d[1], m)
    hi = max(sa, sd)
    ratio = (min(sa, sd) / hi) if hi > 0 else 0.0
    return ratio, sa, sd


def std_shift(x_inj: np.ndarray, base: np.ndarray) -> float:
    b = base.std()
    return float(abs(x_inj.std() - b) / (b if b > 1e-9 else 1.0))


def znorm(x: np.ndarray):
    mu, sd = float(x.mean()), float(x.std())
    sd = sd if sd > 1e-9 else 1.0
    return (x - mu) / sd, mu, sd
