"""Series-length policy of the waveform generators: how many POINTS a row draws.

`BANDS[profile][name] = (lo, hi)` is the whole length policy, inclusive on both ends, in
POINTS; a generator resolves ONE profile into its module-level `LEN` dict and every draw
site reads it.

Profiles: `legacy` (the default) and `v4`, which puts every band on a power-of-two boundary.

`split` bands are PER PIECE (two pieces per row); `positional_copy` bands are per block.
"""
from __future__ import annotations

LEGACY = "legacy"
V4 = "v4"
PROFILES = (LEGACY, V4)

BANDS: dict[str, dict[str, tuple[int, int]]] = {
    LEGACY: {
        # generate_legacy
        "caption": (64, 448),        # caption x5 + periodicity
        "treverse": (16, 64),        # answer = the whole series, as text
        "repair": (16, 96),          # denoise_repair + denoise_span
        "repair_idx": (16, 64),      # denoise_span, index-channel half
        # generate_reasoning
        "default": (16, 128),        # rnd_len's default band (concat)
        "positional_copy": (16, 64),
        "split": (16, 48),           # PER PIECE (two pieces per row)
        "split_idx": (16, 32),       # per piece, index-channel half
        "lead_lag": (32, 128),
        "locate": (48, 128),
        "locate_idx": (48, 64),
        "cont_match": (32, 128),     # context length; the horizon H is separate
        "multi_qa": (32, 128),       # per block
        # generate_arith
        "arith": (8, 48),            # add_c/sub_c/mul/negate + value_readout's ceiling
        "series_op": (8, 64),        # series_add / series_sub
        "threshold_locate": (8, 96),
        # generate_bridge
        "ts2t": (8, 64),
        "t2ts": (8, 56),
    },
    V4: {
        "caption": (64, 512),
        "treverse": (16, 64),
        "repair": (16, 128),
        "repair_idx": (16, 128),
        "default": (16, 128),
        "positional_copy": (16, 128),
        "split": (16, 64),
        "split_idx": (16, 64),
        "lead_lag": (32, 256),
        "locate": (64, 256),
        "locate_idx": (64, 256),
        "cont_match": (32, 256),
        "multi_qa": (32, 256),
        "arith": (8, 64),
        "series_op": (8, 64),
        "threshold_locate": (8, 128),
        "ts2t": (8, 128),
        "t2ts": (8, 56),
    },
}
assert set(BANDS[LEGACY]) == set(BANDS[V4]), "the two profiles must define the same bands"
for _p, _b in BANDS.items():
    for _n, (_lo, _hi) in _b.items():
        assert 0 < _lo <= _hi, f"{_p}/{_n}: empty band {(_lo, _hi)}"


def bands(profile: str) -> dict[str, tuple[int, int]]:
    """-> a COPY of one profile's whole band table (so a generator cannot mutate the spec)."""
    assert profile in BANDS, f"unknown length profile {profile!r}, have {PROFILES}"
    return dict(BANDS[profile])


def band(profile: str, name: str) -> tuple[int, int]:
    """-> (lo, hi) inclusive, in points."""
    b = bands(profile)
    assert name in b, f"length band {name!r} is not in profile {profile!r}"
    return b[name]


def draw(rng, band_: tuple[int, int]) -> int:
    """One length ~ U{lo, hi} (both ends inclusive), in points.

    This is exactly `rng.integers(lo, hi + 1)`: ONE draw from the caller's generator."""
    lo, hi = band_
    return int(rng.integers(lo, hi + 1))


def add_cli(ap) -> None:
    """Register `--len-profile` on a generator's ArgumentParser (default = legacy)."""
    ap.add_argument("--len-profile", choices=list(PROFILES), default=LEGACY,
                    help="series-length policy: legacy = the original bands, "
                         "v4 = power-of-two bands")
