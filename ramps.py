"""Download or inspect small raw ramp cutouts around selected detector positions."""

import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

from download import get_bytes


def get_ramp(row, out):
    filename = row.file.replace("_cal.fits", "_uncal.fits")
    dest = out / (filename[:-5] + ".npz")
    x, y = round(row.detector_x), round(row.detector_y)
    if dest.exists():
        with np.load(dest) as saved:
            if tuple(saved["center"]) != (x, y):
                raise ValueError("Different detector pixel already cached")
        return
    raw = io.BytesIO(get_bytes(filename, 0, 69120))
    primary = fits.Header.fromfile(raw)
    hdr = fits.Header.fromfile(raw)
    start = raw.tell()
    if not (
        primary["FILENAME"] == filename
        and hdr["BITPIX"] == 16
        and hdr["EXTNAME"] == "SCI"
        and hdr["NAXIS4"] == 1
        and hdr.get("BSCALE", 1) == 1
    ):
        raise ValueError("Expected a single-integration 16-bit science ramp")
    nx, ny = hdr["NAXIS1"], hdr["NAXIS2"]
    if min(x, y, nx - x - 1, ny - y - 1) < 8:
        raise ValueError("Ramp patch would cross the detector edge")
    groups = []
    for i in range(hdr["NAXIS3"]):
        offset = start + 2 * nx * (ny * i + y - 8)
        data = get_bytes(filename, offset, 2 * nx * 17)
        patch = np.frombuffer(data, dtype=">i2").reshape(17, nx)[:, x - 8 : x + 9]
        groups.append(patch.astype(np.int32) + hdr.get("BZERO", 0))
    np.savez_compressed(dest, center=[x, y], groups=groups, seconds=primary["TGROUP"])


def inspect_ramp(path):
    with np.load(path) as z:
        groups, center = z["groups"], z["center"]
    y, x = np.mgrid[-8:9, -8:9]
    delta = np.diff(groups.astype(float), axis=0)
    background = np.median(delta[:, np.hypot(x, y) >= 5], axis=1)
    v = delta - background[:, None, None]
    v[:, np.hypot(x, y) > 3] = -np.inf
    _, iy, ix = np.unravel_index(np.argmax(v), v.shape)
    return {
        "file": path.stem + ".fits",
        "x": center[0] + ix - 8,
        "y": center[1] + iy - 8,
        "n_groups": len(groups),
        "max_delta": v[:, iy, ix].max(),
        "delta_DN": " ".join(str(u) for u in v[:, iy, ix]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection", type=Path, help="CSV with file, detector_x, detector_y"
    )
    parser.add_argument("--ramps", type=Path, default=Path("ramps"))
    parser.add_argument("--out", type=Path, default=Path("ramp_diagnostics.csv"))
    args = parser.parse_args()
    args.ramps.mkdir(exist_ok=True, parents=True)
    if args.selection:
        rows = pd.read_csv(args.selection).itertuples()
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda row: get_ramp(row, args.ramps), rows))
    table = pd.DataFrame(
        [inspect_ramp(p) for p in sorted(args.ramps.glob("*_uncal.npz"))]
    )
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))
