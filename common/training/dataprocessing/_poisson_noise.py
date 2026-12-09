"""Sample quantized Poisson noise from an intensity-indexed probability table."""

from functools import cache

import numpy as np
from numpy.typing import NDArray

__all__ = ["sample_poisson_uint8"]

_INTENSITY_BITS = 8
_INTENSITY_COUNT = 1 << _INTENSITY_BITS
_INTENSITY_MASK = _INTENSITY_COUNT - 1
_THRESHOLD_BITS = 32 - _INTENSITY_BITS
_THRESHOLD_SCALE = 1 << _THRESHOLD_BITS
_THRESHOLD_MASK = _THRESHOLD_SCALE - 1
_PHOTONS_PER_LEVEL = 64


@cache
def _poisson_alias_table() -> NDArray[np.uint32]:
    # Import SciPy when the first Poisson sample needs the table.
    from scipy.special import pdtr

    intensities = np.arange(_INTENSITY_COUNT, dtype=np.uint32)
    rates = _PHOTONS_PER_LEVEL * intensities
    # Output y collects counts up to 64 * (y + 1) - 1. The final bin includes
    # all larger counts because the output saturates at 255.
    bin_ends = rates[1:] - 1
    cdf = pdtr(bin_ends[None, :], rates[:, None])
    mass = np.diff(cdf, axis=1, prepend=0.0, append=1.0)

    table_shape = (_INTENSITY_COUNT, _INTENSITY_COUNT)
    thresholds = np.full(table_shape, _THRESHOLD_SCALE, dtype=np.uint32)
    aliases = np.broadcast_to(intensities, table_shape).copy()
    for row, weights in enumerate(mass * _INTENSITY_COUNT):
        small = np.flatnonzero(weights < 1.0).tolist()
        large = np.flatnonzero(weights >= 1.0).tolist()
        # Vose's method fills each underweight bucket from an overweight one.
        while small and large:
            column = small.pop()
            donor = large.pop()
            thresholds[row, column] = round(weights[column] * _THRESHOLD_SCALE)
            aliases[row, column] = donor
            weights[donor] -= 1.0 - weights[column]
            (small if weights[donor] < 1.0 else large).append(donor)

    # Each packed entry holds a 24-bit cutoff and an 8-bit alias. A bucket
    # with a full cutoff uses itself as the alias to cover the last draw.
    aliases = np.where(thresholds == _THRESHOLD_SCALE, intensities, aliases)
    packed = (np.minimum(thresholds, _THRESHOLD_MASK) << _INTENSITY_BITS) | aliases
    table = np.asarray(packed.ravel(), dtype=np.uint32)
    table.setflags(write=False)
    return table


def sample_poisson_uint8(
    image: NDArray[np.uint8], rng: np.random.Generator
) -> NDArray[np.uint8]:
    """Draw the clipped, quantized photon count for each image channel value.

    Parameters
    ----------
    image : numpy.ndarray
        Source RGB pixels in uint8 HWC layout. Each value sets a Poisson rate
        of 64 times its intensity.
    rng : numpy.random.Generator
        Local generator advanced by one uint32 draw per channel value. Its
        high bits select an alias bucket and its low bits select the outcome.

    Returns
    -------
    numpy.ndarray
        RGB uint8 output with the source shape and a 24-bit probability cutoff
        in the sampler. Counts are divided by 64, truncated, and saturated.
    """
    table = _poisson_alias_table()
    draws = rng.integers(0, 1 << 32, image.shape, dtype=np.uint32)
    columns = draws >> _THRESHOLD_BITS
    indices = (image.astype(np.uint32) << _INTENSITY_BITS) | columns
    entries = table[indices]
    primary = (draws & _THRESHOLD_MASK) < (entries >> _INTENSITY_BITS)
    return np.where(primary, columns, entries & _INTENSITY_MASK).astype(np.uint8)
