"""Fractional detector apertures, local backgrounds and artificial-source tests."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import ndtr

from registration import scatter


def grid(center, refs):
    """Matched sky positions, omitting the central arcsecond and bright anchors."""
    y, x = np.mgrid[-14:15, -14:15] * 0.64
    _ra, dec = center
    r = np.hypot(x, y)
    use = (r > 1) & (r < 9)
    axis = np.array([3600 * np.cos(np.deg2rad(dec)), 3600])
    offset = np.column_stack([x[use], y[use]])
    distances = cKDTree((refs - center) * axis).query(offset)[0]
    return np.vstack([center, center + offset[distances > 0.6] / axis])


def patches(z, dq, coords):
    # Each patch is independent so injected objects never overlap one another.
    j, i = np.mgrid[-9:10, -9:10]
    x, y = coords.T
    ix = i[None] + np.rint(x).astype(int)[:, None, None]
    iy = j[None] + np.rint(y).astype(int)[:, None, None]
    on = (ix >= 0) & (iy >= 0) & (ix < z.shape[1]) & (iy < z.shape[0])
    v = z[np.where(on, iy, 0), np.where(on, ix, 0)]
    flags = dq[np.where(on, iy, 0), np.where(on, ix, 0)]
    dx = ix - x[:, None, None]
    dy = iy - y[:, None, None]
    v[~on] = np.nan
    return v, flags, dx, dy


def source(dx, dy, sigma):
    """Unit-total Gaussian integrated over square pixels."""

    def fraction(d):
        return ndtr((d + 0.5) / sigma) - ndtr((d - 0.5) / sigma)

    return fraction(dx) * fraction(dy)


def weights(dx, dy, radius):
    """Integrate the circular aperture using a 12x12 subpixel grid."""
    # Compute only on the boundary, since most of the sky patch gets zero.
    rr = np.hypot(dx, dy)
    a = (rr < radius - 0.708).astype(float)
    edge = abs(rr - radius) <= 0.708
    u, v = dx[edge], dy[edge]
    q = (np.arange(12) + 0.5) / 12 - 0.5
    out = np.zeros(len(u))
    for i in q:
        for j in q:
            out += (u + i) ** 2 + (v + j) ** 2 < radius**2
    a[edge] = out / 144
    return a


def photometer(
    patch, scale, radius=0.12, strict=False, inject=0.0, sigma=0.065, annulus=(5, 9)
):
    """Measure sky-subtracted aperture flux with a missing-area threshold."""
    data, flags, dx, dy = patch
    r = np.hypot(dx, dy)
    a = weights(dx, dy, radius / scale)
    v = data.copy()
    if strict:
        v[(flags & 4) != 0] = np.nan
    if inject:
        v += inject * source(dx, dy, sigma / scale)
    finite = np.isfinite(v)
    valid = np.sum(a * finite, axis=(1, 2)) / np.sum(a, axis=(1, 2))
    bg = (r >= annulus[0]) & (r < annulus[1]) & finite
    # Avoid a median on all-NaN patches for edge positions.
    use = (valid >= (0.995 if strict else 0.90)) & (bg.sum(axis=(1, 2)) >= 85)
    flux = np.full(len(data), np.nan)
    back = np.nanmedian(np.where(bg[use], v[use], np.nan), axis=(1, 2))
    flux[use] = (
        np.nansum(a[use] * (v[use] - back[:, None, None]), axis=(1, 2)) / valid[use]
    )
    return flux, valid


def stack(maps, inverse_var, min_coverage=0.60):
    """Only use frames that contributed to the target for the control grid."""
    use = np.isfinite(maps[:, 0]) & np.isfinite(inverse_var) & (inverse_var > 0)
    w = inverse_var[use, None]
    sub = maps[use]
    den = np.sum(np.isfinite(sub) * w, axis=0)
    num = np.nansum(sub * w, axis=0)
    avg = np.full(len(den), np.nan)
    np.divide(num, den, out=avg, where=(den > 0) & (den >= min_coverage * w.sum()))
    return avg


def summarize(a):
    sky = a[1:][np.isfinite(a[1:])]
    if not len(sky):
        return {"flux": np.nan, "noise": np.nan, "score": np.nan, "n_sky": 0}
    flux = a[0] - np.median(sky)
    noise = scatter(sky)
    return {"flux": flux, "noise": noise, "score": flux / noise, "n_sky": len(sky)}
