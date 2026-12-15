"""Read pipeline prism x1d files and assess sensitivity to wavelength blocks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from astropy import units as u
from astropy.io import fits


def measure(path, low, high, blocks):
    """Inverse-variance mean, formal error and delete-one-block jackknife."""
    if blocks < 2 or low >= high:
        raise ValueError(
            "Specify an increasing wavelength range and at least two blocks"
        )
    with fits.open(path) as hdus:
        extract = [h for h in hdus if h.name == "EXTRACT1D"]
        if len(extract) != 1:
            raise ValueError("Expected one EXTRACT1D table per file")
        h = extract[0]

        def values(name, unit):
            return h.data[name].astype(float) * u.Unit(h.columns[name].unit).to(unit)

        w = values("WAVELENGTH", u.um)
        f = values("FLUX", u.nJy)
        err = values("FLUX_ERROR", u.nJy)
        good = (
            (h.data["DQ"] == 0)
            & (err > 0)
            & np.isfinite(f + err)
            & (w >= low)
            & (w < high)
        )
        wt = err[good] ** -2
        labels = np.floor((w[good] - low) * blocks / (high - low)).astype(int)
        if len(np.unique(labels)) != blocks:
            raise ValueError("At least one wavelength block lacks valid samples")
        leave = np.array(
            [
                np.average(f[good][labels != i], weights=wt[labels != i])
                for i in range(blocks)
            ]
        )
        return {
            "file": Path(path).name,
            "ra": h.header.get("SRCRA"),
            "dec": h.header.get("SRCDEC"),
            "version": hdus[0].header.get("CAL_VER"),
            "low_um": low,
            "high_um": high,
            "n_samples": len(wt),
            "mean_nJy": np.average(f[good], weights=wt),
            "formal_nJy": 1 / np.sqrt(wt.sum()),
            "n_blocks": blocks,
            "jackknife_nJy": np.sqrt(
                (blocks - 1) / blocks * np.sum((leave - leave.mean()) ** 2)
            ),
            "omit_min": leave.min(),
            "omit_max": leave.max(),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--low", type=float, default=2.3)
    p.add_argument("--high", type=float, default=4.8)
    p.add_argument("--blocks", type=int, default=10)
    args = p.parse_args()
    rows = [measure(path, args.low, args.high, args.blocks) for path in args.inputs]
    print(pd.DataFrame(rows).to_csv(index=False), end="")
