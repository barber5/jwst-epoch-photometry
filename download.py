"""Download calibrated JWST NIRCam cutouts from public MAST FITS byte ranges."""

import argparse
import csv
import io
import re
import subprocess
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS, FITSFixedWarning

MAST = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/"


def get_bytes(name, start, length):
    if not re.fullmatch(r"jw\d+_\d+_\d+_nrc[ab]long_(?:un)?cal\.fits", name):
        raise ValueError(f"Unexpected exposure name {name}")
    run = subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--max-time",
            "100",
            "--max-filesize",
            str(length),
            "-r",
            f"{start}-{start + length - 1}",
            MAST + name,
        ],
        stdout=subprocess.PIPE,
        check=True,
    )
    if len(run.stdout) != length:
        raise OSError("Truncated HTTP response")
    return run.stdout


def ext_header(name, offset):
    raw = io.BytesIO(get_bytes(name, offset, 8640))
    header = fits.Header.fromfile(raw)
    return header, offset + raw.tell()


def read_rows(name, start, header, x0, y0, side):
    nx = header["NAXIS1"]
    if header["BITPIX"] not in (32, -32):
        raise ValueError("Only 32-bit FITS extensions supported")
    raw = get_bytes(name, start + y0 * nx * 4, side * nx * 4)
    dtype = ">i4" if header["BITPIX"] == 32 else ">f4"
    roi = np.frombuffer(raw, dtype=dtype).reshape(side, nx)[:, x0 : x0 + side]
    if header.get("BSCALE", 1) != 1:
        raise ValueError("Unexpected BSCALE")
    if dtype == ">i4":
        return (roi.astype(np.int64) + header.get("BZERO", 0)).astype(np.uint32)
    if header.get("BZERO", 0) != 0:
        raise ValueError("Unexpected BZERO")
    return roi.astype(np.float32)


def download(name, args):
    target = args.output / (name[:-5] + ".npz")
    if target.exists():
        with np.load(target) as z:
            if (
                np.allclose(z["center"], [args.ra, args.dec], rtol=0, atol=1e-9)
                and z["science"].shape[0] == 2 * args.radius + 1
            ):
                return "cached " + name
        raise ValueError(
            "Use a new output directory for different coordinates or radius"
        )
    raw = io.BytesIO(get_bytes(name, 0, 69120))
    primary = fits.Header.fromfile(raw)
    science = fits.Header.fromfile(raw)
    start = raw.tell()
    nx, ny = science["NAXIS1"], science["NAXIS2"]
    if (
        primary["FILENAME"] != name
        or primary["PUPIL"] != "CLEAR"
        or science["EXTNAME"] != "SCI"
        or science["BUNIT"] != "MJy/sr"
    ):
        raise ValueError("Unexpected calibration or pupil")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        x, y = WCS(science).all_world2pix([[args.ra, args.dec]], 0)[0]
    radius = args.radius
    side = 2 * radius + 1
    if not (0 <= x < nx and 0 <= y < ny):
        return f"outside {name} {x:.1f} {y:.1f}"
    if side > min(nx, ny):
        raise ValueError("Requested cutout exceeds detector")
    x0 = int(np.clip(round(x) - radius, 0, nx - side))
    y0 = int(np.clip(round(y) - radius, 0, ny - side))
    span = ((nx * ny * 4 + 2879) // 2880) * 2880
    a = read_rows(name, start, science, x0, y0, side)
    fields = {}
    for label in ["ERR", "DQ"]:
        hdr, start = ext_header(name, start + span)
        if (hdr["EXTNAME"], hdr["NAXIS1"], hdr["NAXIS2"]) != (label, nx, ny):
            raise ValueError("Unexpected FITS layout")
        fields[label] = read_rows(name, start, hdr, x0, y0, side)
    tmp = target.with_suffix(".part")
    with tmp.open("wb") as file:
        np.savez_compressed(
            file,
            primary=primary.tostring(),
            header=science.tostring(),
            science=a,
            error=fields["ERR"],
            dq=fields["DQ"],
            origin=[x0, y0],
            center=[args.ra, args.dec],
        )
    tmp.replace(target)
    return f"saved {name} {x - x0:.1f} {y - y0:.1f}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--ra", type=float, required=True)
    parser.add_argument("--dec", type=float, required=True)
    parser.add_argument("--radius", type=int, default=185)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("frames"))
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with args.manifest.open() as file:
        names = list(dict.fromkeys(row["file"] for row in csv.DictReader(file)))
    failures = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {name: pool.submit(download, name, args) for name in names}
        for name, future in futures.items():
            try:
                print(future.result(), flush=True)
            except (
                OSError,
                ValueError,
                KeyError,
                subprocess.CalledProcessError,
            ) as exc:
                failures.append(name)
                print(name, str(exc), flush=True)
    if failures:
        raise SystemExit(
            f"Missing {len(failures)} files. Retry the same command to resume."
        )
