"""Prior fields to sample: where data is worth collecting on the grid."""
import numpy as np

from marlas import ASSUMPTIONS


def gmm_field(h=30, w=30, n_components=None, rng=None):
    """Mixture of Gaussians on an h x w grid, scaled so the peak is 1.0 (the paper's training map)."""
    rng = np.random.default_rng(rng)
    lo, hi = ASSUMPTIONS['gmm_components']
    if n_components is None:
        n_components = int(rng.integers(lo, hi + 1))
    s_lo, s_hi = ASSUMPTIONS['gmm_sigma']
    ys, xs = np.mgrid[0:h, 0:w]
    field = np.zeros((h, w))
    for _ in range(n_components):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        sigma = rng.uniform(s_lo, s_hi)
        weight = rng.uniform(0.5, 1.0)
        field += weight * np.exp(-((ys - cy) ** 2 + (xs - cx) ** 2) / (2 * sigma ** 2))
    return field / field.max()


def hot_map(seed):
    """Value map for the 5 x 5 arena: 1 to 3 hotspots on a low background, peak 1.

    The seed decides the map, so everyone gets the same maps (A, B, C are 20000, 20001, 20002).
    """
    rng = np.random.default_rng(seed)
    cells = np.indices((5, 5)).transpose(1, 2, 0).astype(float)
    field = np.full((5, 5), 0.05)
    for _ in range(rng.integers(1, 4)):
        centre = rng.uniform(-0.5, 4.5, 2)
        width = rng.uniform(0.5, 1.2)
        height = rng.uniform(0.5, 1.0)
        field += height * np.exp(-((cells - centre) ** 2).sum(2) / (2 * width * width))
    return field / field.max()
