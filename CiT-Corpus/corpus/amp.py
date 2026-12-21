"""Row amplitude policy of the waveform generators: how big a row's numbers are.

Every waveform comes out of `corpus.wavelib` at one fixed amplitude (`AMP_TARGET = 100`,
baseline in +-40).  `amp_mode = "logk"` spreads the rows over scales with ONE draw per row:
peak-normalise the row (shape and relative structure, including the DC offset, are kept)
and multiply by

    A = 10 ** logA ,   logA ~ Uniform(-2, 4)

so the realised scale exponent k = ceil(log10 A) is uniform over {-1, 0, 1, 2, 3, 4} (1/6
each) and the within-decade z_max = A / 10**k is log-uniform on (0.1, 1].

Contract for callers
--------------------
1. Waveforms are drawn in LEGACY units first and rescaled ONCE, with `fit` given EXACTLY the
   series union that the row then hands to `policy.row_stats`.  That is what makes the
   realised k equal `Amp.k`, and it keeps every pre-rescale guard (spike sizes, "not
   constant", offset regimes) in the units those constants were written for.
2. After `fit`, a raw-unit constant that is compared against POST-rescale values must be
   multiplied by `Amp.a` (the legacy-units -> row-units factor).  Ratios and z-space margins
   need no change: the transform is a single positive factor on the whole row.
3. Numbers written into the answer text use `Amp.fmt` / `Amp.dec`, which are
   `codec.fmt_val` / `codec.decimals(k) = 4 - k`.  In legacy mode they use 2 decimals
   (k_text = 2).

`amp_mode = "legacy"` is the default: `fit` returns 1.0, `mul` returns its inputs untouched,
and the amplitude rng is never drawn from (it lives on its own SeedSequence child, so a logk
build reproduces the legacy waveform stream point for point -- only the size changes).

Units: `A`, `a`, `peak` are raw data units; `logA` is a base-10 exponent; `k` is the scale
exponent (Scale = 10**k).
"""
from __future__ import annotations

import numpy as np

from corpus import codec

LEGACY = "legacy"
LOGK = "logk"
MODES = (LEGACY, LOGK)

K_MIN, K_MAX = -1, 4             # the scale exponents this policy produces, each 1/6
LOG_A_LO, LOG_A_HI = float(K_MIN - 1), float(K_MAX)   # log10 A ~ U(LO, HI) -> k = ceil()
AMP_STREAM = 7                   # spawn-key suffix of the amplitude draw (its own child)
LEGACY_K_TEXT = 2                # legacy rows quote raw values at 2 decimals
STORE_DEC = 6                    # on-disk precision of a json series (the row writers'
                                 # `np.round(x, 6)`); `mul` rounds to it so that a fact
                                 # quoted in the text is computed from the value that is
                                 # actually stored.


def _floor_target(k: int) -> float:
    """One storage step above the floor of decade `k`: the smallest peak that still snaps
    (at STORE_DEC) to a value whose `codec.scale_k` is `k`.  Units: raw data units."""
    return 10.0 ** (k - 1) + 10.0 ** (-STORE_DEC)


class Amp:
    """One row's amplitude policy.

    Attributes
    ----------
    mode : "legacy" | "logk"
    A    : target peak of the row in raw units (None in legacy mode)
    k    : the row's scale exponent (legacy: LEGACY_K_TEXT)
    a    : legacy-units -> row-units factor; 1.0 until `fit` is called, and always 1.0 in
           legacy mode
    """

    __slots__ = ("mode", "A", "k", "a")

    def __init__(self, mode: str, log_a: float | None = None) -> None:
        assert mode in MODES, f"unknown amp_mode {mode!r}"
        self.mode = mode
        self.a = 1.0
        if mode == LEGACY:
            self.A, self.k = None, LEGACY_K_TEXT
        else:
            assert log_a is not None, "logk mode needs a log10 amplitude"
            self.A = float(10.0 ** float(log_a))
            self.k = codec.scale_k([self.A])
            if self.k < K_MIN:
                # only reachable when the draw returns exactly LOG_A_LO (A = 10**(K_MIN-1)).
                # The row is lifted to the bottom of the K_MIN decade -- see `_floor_target`.
                self.k = K_MIN
                self.A = _floor_target(K_MIN)

    # ---------------------------------------------------------------- amplitude
    def _target(self, peak: float) -> float:
        """The peak the scaled row should land on, after the STORE_DEC snap.

        Normally `A`.  A row whose `A` sits within half a storage step ABOVE its decade
        floor would snap DOWN onto the floor (`round(0.01000013, 6) == 0.01`), and
        `scale_k` would then return k-1.  Such a row is lifted to one storage step above
        the floor: deterministic, no redraw, and it keeps the drawn k (which is why `fit`
        can assert the realised k below)."""
        a = self.A / peak
        if codec.scale_k([float(np.round(peak * a, STORE_DEC))]) >= self.k:
            return self.A
        return _floor_target(self.k)

    def fit(self, *arrays) -> float:
        """Set and return `a` from the row's series union.

        `arrays` are (L,) raw-unit series in LEGACY units and must be exactly the union the
        row hands to `policy.row_stats`; the peak of the scaled union is then `A`, so the
        row's scale exponent is `self.k` by construction.  Legacy mode returns 1.0 without
        touching the arrays."""
        if self.mode == LEGACY:
            return 1.0
        v = np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in arrays])
        v = v[np.isfinite(v)]
        assert v.size, "amp.fit: empty union"
        peak = float(np.max(np.abs(v)))
        assert peak > 0.0, "amp.fit: all-zero union has no scale to normalise"
        a = self._target(peak) / peak
        # fp: peak * (A/peak), and then its STORE_DEC rounding, can land a hair ABOVE A and
        # bump the decade.  Walk `a` down until the realised exponent is the drawn one.
        while codec.scale_k([np.round(peak * a, STORE_DEC)]) > self.k:
            a = float(np.nextafter(a, 0.0))
        # k is checked on the scaled, SNAPPED series -- exactly what `policy.row_stats`
        # will see.
        assert codec.scale_k([np.round(peak * a, STORE_DEC)]) == self.k, \
            f"amp.fit: peak {peak} * {a} does not realise k={self.k}"
        self.a = a
        return a

    def mul(self, *arrays):
        """Scale series into row units.  -> one array, or a tuple when given several.

        Legacy mode returns the inputs unchanged (same objects).  In logk mode the result
        is rounded to the on-disk precision (STORE_DEC), so every fact the builder derives
        afterwards is derived from the value the row will actually store."""
        if self.mode == LEGACY:
            return arrays[0] if len(arrays) == 1 else arrays
        out = tuple(self._one(x) for x in arrays)
        return out[0] if len(out) == 1 else out

    def _one(self, x) -> np.ndarray:
        """Scale one series and snap it to the on-disk precision (see STORE_DEC)."""
        return np.round(np.asarray(x, dtype=np.float64) * self.a, STORE_DEC)

    def mul_list(self, arrays: list) -> list:
        """Scale a LIST of series into row units -> list (the unambiguous form of `mul`
        for the multi-block builders, whose block count varies per row)."""
        if self.mode == LEGACY:
            return list(arrays)
        return [self._one(x) for x in arrays]

    def check(self, st: dict) -> None:
        """Assert the row's `stats` block realises the drawn scale (logk only).

        `fit` already guarantees this for the union it was given, so a failure here means
        the builder handed `row_stats` a DIFFERENT union (a series that was not scaled, or
        one derived after the rescale that grew past the decade)."""
        if self.mode == LOGK:
            assert abs(st["scale"] - 10.0 ** self.k) < 1e-12 * 10.0 ** self.k, \
                f"amp: fitted k={self.k} (A={self.A}) but the row's stats say " \
                f"scale={st['scale']} -- row_stats saw a DIFFERENT set of values than " \
                "fit(): either a series that was never scaled, or one derived after the " \
                "rescale.  (A decade slip from the STORE_DEC snap cannot reach here: " \
                "fit() asserts the realised k on the snapped peak.)"

    # ---------------------------------------------------------------- number grammar
    @property
    def dec(self) -> int:
        """Decimal places of raw numbers quoted in this row's text (`codec.decimals`)."""
        return codec.decimals(self.k)

    @property
    def unit(self) -> float:
        """The "1.0" of the row's constant grammar: 10**(k-2), i.e. 1.0 at the legacy k=2.

        Used by the arithmetic tasks, whose stated constant must be a round number at the
        row's size."""
        return 10.0 ** (self.k - 2)

    def val(self, v: float) -> float:
        """Raw value -> the float the answer text will show (rounded to `dec` places)."""
        return float(np.round(float(v), self.dec))

    def fmt(self, v: float) -> str:
        """Raw value -> answer text, through `codec.fmt_val` (4 - k decimals)."""
        return codec.fmt_val(float(v), self.k)


def draw(mode: str, root_seed: int, spawn_key: tuple[int, ...]) -> Amp:
    """One row's `Amp`, seeded on a SEPARATE SeedSequence child of the row's key.

    `spawn_key` is the builder's own per-row key; the amplitude draw appends `AMP_STREAM`,
    so it consumes nothing from the waveform stream and a logk build draws the very same
    shapes, lengths, noises and templates as the legacy build of the same shard."""
    assert mode in MODES, f"unknown amp_mode {mode!r}"
    if mode == LEGACY:
        return Amp(LEGACY)
    rng = np.random.default_rng(np.random.SeedSequence(
        root_seed, spawn_key=tuple(spawn_key) + (AMP_STREAM,)))
    return Amp(LOGK, log_a=float(rng.uniform(LOG_A_LO, LOG_A_HI)))


def add_cli(ap) -> None:
    """Register `--amp-mode` on a generator's ArgumentParser (default = legacy)."""
    ap.add_argument("--amp-mode", choices=list(MODES), default=LEGACY,
                    help="row amplitude policy: legacy = the waveform library's own sizes, "
                         "logk = peak-normalise and multiply by 10**U(-2,4)")
