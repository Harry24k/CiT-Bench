import hashlib

import numpy as np


def rng_for(seed, key):
    digest = hashlib.blake2b(f"{seed}|{key}".encode(), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def decimals_for(sigma):
    return int(np.clip(np.ceil(-np.log10(sigma)) + 1, 0, 3))
