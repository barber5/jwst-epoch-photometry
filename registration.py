"""Local WCS translation from reference objects away from the science target."""

import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning
from scipy.ndimage import gaussian_filter, maximum_filter


def scatter(x, axis=None):
    center = np.nanmedian(x, axis=axis, keepdims=True)
    return 1.482602 * np.nanmedian(np.abs(x - center), axis=axis)


def make_wcs(header):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header)


def centroid(image, x, y, sigma, radius):
    """Iteratively apply a Gaussian window, with background from its outer rim."""
    x0, y0 = round(x), round(y)
    if min(x0, y0, image.shape[0] - 1 - y0, image.shape[1] - 1 - x0) < radius:
        return None
    a = image[y0 - radius : y0 + radius + 1, x0 - radius : x0 + radius + 1]
    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    rr = np.hypot(xx, yy)
    edge = a[(rr >= 0.70 * radius) & (rr <= radius)]
    if np.isfinite(edge).sum() < 20:
        return None
    a = a - np.nanmedian(edge)
    noise = scatter(edge)
    if not noise > 0:
        return None
    dx, dy = 0.0, 0.0
    for _ in range(8):
        w = np.exp(-0.5 * ((xx - dx) ** 2 + (yy - dy) ** 2) / sigma**2)
        f = np.nansum(a * w)
        if f < 5 * noise * np.sqrt(np.sum(w * w)):
            return None
        dx = np.nansum(xx * a * w) / f
        dy = np.nansum(yy * a * w) / f
        if np.hypot(dx, dy) > 0.60 * radius:
            return None
    return np.array([x0 + dx, y0 + dy])


def references(path, center):
    image, header = fits.getdata(path, header=True)
    wcs = make_wcs(header)
    x, y = wcs.all_world2pix([center], 0)[0]
    yy, xx = np.indices(image.shape)
    r = np.hypot(xx - x, yy - y)
    scale = np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600
    use = (r * scale >= 1.0) & (r * scale <= 10.6)
    smooth = gaussian_filter(np.nan_to_num(image), 0.056 / scale)
    threshold = np.median(smooth[use]) + 12 * scatter(smooth[use])
    is_peak = smooth == maximum_filter(smooth, 2 * round(0.44 / scale) + 1)
    pos = []
    for iy, ix in np.argwhere(use & is_peak & (smooth > threshold)):
        c = centroid(image, int(ix), int(iy), 0.105 / scale, round(0.48 / scale))
        if c is not None:
            pos.append(c)
    if len(pos) < 4:
        raise ValueError("Insufficient reference sources")
    return wcs.all_pix2world(pos, 0)


def read_frame(path):
    with np.load(path, allow_pickle=False) as data:
        primary = fits.Header.fromstring(str(data["primary"]))
        header = fits.Header.fromstring(str(data["header"]))
        wcs = make_wcs(header)
        unit = header["PIXAR_SR"] * 1e15
        z = data["science"].astype(float) * unit
        err, dq = data["error"].astype(float) * unit, data["dq"]
        origin, center = data["origin"], data["center"]
    # Retain ramp-fitted jump pixels in the main run and flag them separately.
    excluded = (dq & (1 | 2 | 8 | 16)) != 0
    z[excluded | ~np.isfinite(err) | (err <= 0)] = np.nan
    return primary, wcs, origin, center, z, dq


def align(path, refs):
    _h, wcs, origin, _center, z, _dq = read_frame(path)
    scale = np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600
    coords = wcs.all_world2pix(refs, 0) - origin
    rows = []
    for i, (x, y) in enumerate(coords):
        c = centroid(z, x, y, 0.105 / scale, round(0.48 / scale))
        if c is not None:
            rows.append([i, *c, *(c - [x, y])])
    if len(rows) < 4:
        raise ValueError(f"only {len(rows)} measurable anchors")
    rows = np.asarray(rows)
    errors = rows[:, 3:]
    resid = np.linalg.norm(errors - np.median(errors, axis=0), axis=1)
    rows = rows[resid < max(0.4, 3 * scatter(resid))]
    if len(rows) < 4:
        raise ValueError(f"only {len(rows)} consistent anchors")
    offset = np.median(rows[:, 3:], axis=0)
    rms = np.median(np.linalg.norm(rows[:, 3:] - offset, axis=1))
    if rms > 0.35:
        raise ValueError(f"large registration residual {rms:.2f} pix")
    return offset, rms, rows
