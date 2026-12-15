"""Fixed-sky photometry of calibrated NIRCam cutouts, including control positions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from apertures import grid, patches, photometer, stack, summarize
from registration import align, read_frame, references, scatter

METHODS = {
    "main": {},
    "strict": {"strict": True},
    "small": {"radius": 0.08},
    "large": {"radius": 0.16},
    "sky": {"annulus": (4, 7)},
}
WIDTHS = (0.065, 0.090)


def measure(path, ref, positions, center, band):
    h, wcs, origin, target, z, dq = read_frame(path)
    if h["FILTER"] != band or not np.allclose(target, center, rtol=0, atol=1e-9):
        raise ValueError("Input exposures must share one filter and target")
    row = {
        "file": h["FILENAME"],
        "visit": h["FILENAME"][:13],
        "date": h["DATE-OBS"],
        "year": int(h["DATE-OBS"][:4]),
        "seconds": h["EFFEXPTM"],
        "pipeline": h["CAL_VER"],
    }
    try:
        offset, residual, anchors = align(path, ref)
    except ValueError as error:
        row.update(status=str(error))
        return row, None
    scale = np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600
    target_xy = wcs.all_world2pix(positions, 0) - origin + offset
    patch = patches(z, dq, target_xy)
    _, flags, dx, dy = patch
    affected = np.hypot(dx[0], dy[0]) < 0.12 / scale
    row.update(
        n_ref=len(anchors),
        dx=offset[0],
        dy=offset[1],
        residual_pix=residual,
        jump_pixels=int(((flags[0] & 4) != 0)[affected].sum()),
        detector_x=target_xy[0, 0] + origin[0],
        detector_y=target_xy[0, 1] + origin[1],
    )
    outputs = {}
    for name, kw in METHODS.items():
        f, valid = photometer(patch, scale, **kw)
        outputs[name] = f
        if name == "main":
            row.update(
                **summarize(f),
                valid_fraction=valid[0],
                status="accepted" if np.isfinite(f[0]) else "masked aperture or sky",
            )
    for sigma in WIDTHS:
        # Actual detector patches with artificial signals added before sky measurement.
        # The injected sources have a total of 6 nJy, prior to aperture losses.
        outputs[str(sigma)] = photometer(patch, scale, inject=6.0, sigma=sigma)[0]
    coords = wcs.all_world2pix(ref, 0) - origin + offset
    outputs["refs"] = photometer(patches(z, dq, coords), scale)[0]
    outputs["uncorrected"] = photometer(patches(z, dq, target_xy - offset), scale)[0]
    return row, outputs


def analyze(args):
    args.output.mkdir(exist_ok=True, parents=True)
    files = sorted(args.frames.glob("*_cal.npz"))
    if not files:
        raise ValueError("No input frames")
    h, _, _, center, _, _ = read_frame(files[0])
    refs = references(args.reference, center)
    positions = grid(center, refs)
    records, arrays, meta = [], [], []
    ramp_map = {}
    if args.ramp_table is not None:
        diagnostic = pd.read_csv(args.ramp_table)
        ramp_map = {
            r.file.replace("_uncal.fits", "_cal.fits"): r.max_delta
            for r in diagnostic.itertuples()
        }
    for p in files:
        row, data = measure(p, refs, positions, center, h["FILTER"])
        if data is not None and args.ramp_table is not None:
            peak = ramp_map[row["file"]]
            row["max_delta_DN"] = peak
            if not np.isfinite(peak) or peak > args.max_delta:
                row["status"] = "raw ramp cut"
                data = None
        records.append(row)
        if data is not None:
            meta.append(row)
            arrays.append(data)

    def write(name, rows):
        pd.DataFrame(rows).to_csv(
            args.output / (name + ".csv"), index=False, float_format="%.9g"
        )

    write("frames", records)
    registered = [
        {k: r[k] for k in ("file", "detector_x", "detector_y")}
        for r in records
        if "detector_x" in r
    ]
    if registered:
        write("ramp_selection", registered)
    if not arrays:
        raise ValueError("No usable registrations")
    cube = {k: np.array([a[k] for a in arrays]) for k in arrays[0]}
    years = np.array([x["year"] for x in meta])
    visits = np.array([x["visit"] for x in meta])
    labels = np.array([x["file"] for x in meta])
    early, late = years == args.early, years == args.late
    results = []
    removals = []
    injections = []
    controls = []
    for method in [*METHODS, "uncorrected"]:
        maps = cube[method]
        weights = scatter(maps[:, 1:], axis=1) ** -2
        good = np.isfinite(maps[:, 0]) & np.isfinite(weights) & (weights > 0)

        def mean(group, image=maps, good=good, weights=weights):
            return stack(image[group & good], weights[group & good])

        for year in sorted(set(years)):
            group = years == year
            results.append(
                dict(
                    method=method,
                    epoch=str(year),
                    n=int((group & good).sum()),
                    **summarize(mean(group)),
                )
            )
        a, b = mean(early), mean(late)
        results.append(
            dict(
                method=method,
                epoch="difference",
                n=int(((early | late) & good).sum()),
                **summarize(a - b),
            )
        )
        if method != "main":
            continue
        if not (np.isfinite(a[0]) and np.isfinite(b[0])):
            raise ValueError("Both requested years need usable frames")

        # A per-position median is insensitive to a single unusually bright exposure.
        def median_map(group, maps=maps, good=good):
            sub = maps[group & good]
            if not len(sub):
                return np.full(maps.shape[1], np.nan)
            valid = np.isfinite(sub).sum(axis=0) >= len(sub) * 0.60
            result = np.full(maps.shape[1], np.nan)
            result[valid] = np.nanmedian(sub[:, valid], axis=0)
            return result

        for year in sorted(set(years)):
            group = years == year
            results.append(
                dict(
                    method="median",
                    epoch=str(year),
                    n=int((group & good).sum()),
                    **summarize(median_map(group)),
                )
            )
        results.append(
            dict(
                method="median",
                epoch="difference",
                n=int(((early | late) & good).sum()),
                **summarize(median_map(early) - median_map(late)),
            )
        )
        write(
            "sky",
            {
                "ra": positions[:, 0],
                "dec": positions[:, 1],
                "early": a,
                "late": b,
                "difference": a - b,
            },
        )
        for visit in sorted(set(visits)):
            sel = visits == visit
            results.append(
                dict(
                    method="visit",
                    epoch=visit,
                    n=int((sel & good).sum()),
                    **summarize(mean(sel)),
                )
            )
        for key, grp in [("frame", labels), ("visit", visits)]:
            for omit in sorted(set(grp[(early | late) & good])):
                j = grp != omit
                removals.append(
                    dict(
                        unit=key,
                        omitted=omit,
                        **summarize(mean(early & j) - mean(late & j)),
                    )
                )
        for sigma in WIDTHS:
            simulated = cube[str(sigma)]
            # Use the same fixed registration, exposure selection and weights.
            aa, bb = mean(early, simulated), mean(late, simulated)
            common = np.isfinite(a + b + aa + bb)
            common[0] = False
            response_a = aa[common] - a[common]
            response_b = bb[common] - b[common]
            late_sky = b[common] - np.median(b[common])

            for label, amp in [
                ("fixed", 1.0),
                ("early_matched", summarize(a)["flux"] / np.median(response_a)),
            ]:
                recovered = late_sky + amp * response_b
                delta = (
                    amp * (response_a - response_b)
                    + a[common]
                    - b[common]
                    - np.median(a[common] - b[common])
                )
                if sigma == WIDTHS[0] and label == "early_matched":
                    write(
                        "recovery_trials",
                        {
                            "ra": positions[common, 0],
                            "dec": positions[common, 1],
                            "recovered_late": recovered,
                            "constant_difference": delta,
                        },
                    )
                injections.append(
                    {
                        "profile_sigma_arcsec": sigma,
                        "level": label,
                        "n": common.sum(),
                        "input_total": 6 * amp,
                        "early_response": np.median(response_a) * amp,
                        "late_response": np.median(response_b) * amp,
                        "median_recovered": np.median(recovered),
                        "recovered_gt_3mad": np.mean(recovered > 3 * scatter(late_sky)),
                        "recovered_le_target": np.sum(
                            recovered <= summarize(b)["flux"]
                        ),
                        "median_constant_delta": np.median(delta),
                        "constant_delta_ge_target": np.sum(
                            delta >= summarize(a - b)["flux"]
                        ),
                    }
                )
        for i, (ra, dec) in enumerate(refs):
            comb = []
            for group in [early, late]:
                m = group & good & np.isfinite(cube["refs"][:, i])
                comb.append(
                    np.average(cube["refs"][m, i], weights=weights[m])
                    if m.sum() >= 2
                    else np.nan
                )
            controls.append(
                {
                    "ra": ra,
                    "dec": dec,
                    "early": comb[0],
                    "late": comb[1],
                    "ratio": comb[1] / comb[0],
                }
            )
    write("measurements", results)
    write("leave_one_out", removals)
    write("injections", injections)
    write("controls", controls)
    print(
        pd.DataFrame(results)
        .query("method=='main' or epoch=='difference'")
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "reference", type=Path, help="Aligned FITS image with a celestial WCS"
    )
    parser.add_argument("--frames", type=Path, default=Path("frames"))
    parser.add_argument("--output", type=Path, default=Path("tables"))
    parser.add_argument("--early", required=True, type=int)
    parser.add_argument("--late", required=True, type=int)
    parser.add_argument(
        "--ramp-table", type=Path, help="Optional raw diagnostics from ramps.py"
    )
    parser.add_argument(
        "--max-delta",
        type=float,
        default=100.0,
        help="Raw DN threshold if a ramp table is supplied",
    )
    args = parser.parse_args()
    if args.early >= args.late:
        parser.error("early must precede late")
    analyze(args)
