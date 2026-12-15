# JWST epoch photometry

Measure a fixed sky position in individual JWST NIRCam long-wavelength exposures and compare two years of observations. The code works on native calibrated pixels. A reference mosaic supplies positions of neighboring objects for registration. All target fluxes come from the individual exposures.

This research toolkit includes artificial-source recovery, a raw detector ramp diagnostic, and a separate utility for wavelength averages in single-source NIRSpec prism spectra. The repository contains code and synthetic tests. Supply your own public observation list, reference image and coordinates.

## Setup

Use Python 3.12 and curl with HTTPS support. From the repository directory, run the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

The seven synthetic tests run offline and cover fractional apertures, source injection, detector edges, quality masks, registration, weighted coverage, FITS integer conversion and spectral statistics.

## Run an imaging comparison

Create an empty working directory for each target and filter. Use a CSV with a column named `file` containing public MAST product names ending in `_nrcalong_cal.fits` or `_nrcblong_cal.fits`. Include calibrated exposures from the same filter with a clear pupil. Extra columns are ignored. Use a north-up reference FITS image with a celestial WCS and enough bright objects within 10.6 arcseconds. Set RA and DEC to decimal degrees and EARLY and LATE to calendar years.

```sh
python download.py exposures.csv --ra "$RA" --dec "$DEC" --output frames
python analyze.py reference.fits --frames frames --early "$EARLY" --late "$LATE"
```

The downloader requests FITS byte ranges from the public [MAST archive](https://mast.stsci.edu/). It expects the standard SCI, ERR, DQ layout and uncompressed full-frame NIRCam images. It retains local detector cutouts and their original headers. Rerun to resume a partial download. Check the log for off-detector positions. The analyzer reads every calibrated NPZ in the frames directory. Avoid stale files from previous runs.

### Optional raw detector check

```sh
python ramps.py --selection tables/ramp_selection.csv --out ramps.csv
python analyze.py reference.fits --early "$EARLY" --late "$LATE" \
    --ramp-table ramps.csv --max-delta 100 --output screened
```

The first command uses public uncalibrated single-integration files. The output reports the largest positive difference between consecutive groups within three pixels of the rounded detector position after subtracting a local background. The second command rejects whole exposures above the specified threshold in detector counts. This heuristic is intended for sensitivity checks on faint sources. Review the chosen threshold for your sky brightness, source flux, readout and group time. A large increment alone cannot identify a cosmic ray. Reuse the same frame list for both passes.

## Interpreting the outputs

- **frames.csv** records visit, quality status, detector coordinates, shifts, registration residuals and uncorrected aperture measurements in nJy. The pipeline surface brightness is scaled by PIXAR_SR. See the [NIRCam calibration guide](https://jwst-docs.stsci.edu/jwst-near-infrared-camera/nircam-performance/nircam-absolute-flux-calibration-and-zeropoints). The reference object search excludes the central arcsecond. At least four consistent anchors and a median positional residual of at most 0.35 detector pixels are required.
- **measurements.csv** contains annual means, visit estimates and an early-minus-late comparison. The main aperture has a 0.12 arcsecond radius. Local backgrounds use the median from 5 to 9 detector pixels. Masked aperture areas up to 10% receive an area correction. A stricter variant masks jump flags and requires 99.5% coverage. Additional variants use smaller and larger apertures, an alternate sky annulus, a median stack and nominal WCS positions. Aperture fluxes have no correction for light outside the aperture.
- **sky.csv** starts with the target followed by a common sky grid. Positions lie 1–9 arcseconds from the target, with a 0.64 arcsecond pitch and a 0.6 arcsecond exclusion around each registration anchor. Frame weights are inverse robust local variances. Sky positions must retain at least 60% of the available target weight per epoch. Each stacked map and the difference map are summarized relative to their own local median. Scatter is 1.482602 times the median absolute deviation. The score is a local contrast measure. Crowding, correlated noise and target selection prevent a direct conversion into a discovery probability.
- **injections.csv** describes simulated sources added to the native detector patches before background measurement. The profiles are pixel-integrated Gaussians with widths of 0.065 and 0.090 arcseconds. The fixed test uses 6 nJy total flux. The matched test rescales the measured injection response to reproduce the early aperture flux. The simulations hold registration, frame weights and masks fixed, neglect additional photon noise and approximate the telescope PSF. Sky grid trials can overlap in their background annuli. **recovery_trials.csv** retains each matched trial for the narrower profile.
- **controls.csv** compares the registration objects in both epochs. **leave_one_out.csv** tests the influence of each frame and visit. The presence of the same raw observations in several tests makes these diagnostics statistically dependent.

## NIRSpec utility

```sh
python spectra.py first_x1d.fits second_x1d.fits --low 2.3 --high 4.8 --blocks 10
```

This reads a single EXTRACT1D table per file, converts observed wavelengths to micrometres and flux densities to nJy, and excludes nonzero quality flags. The CSV gives an inverse-variance mean, formal uncertainty and delete-one-block wavelength jackknife. Check the source coordinates and the extraction setup yourself. The uncertainties omit common calibration and slit losses.

## Scope

The programs operate on already calibrated data, with the optional raw diagnostic described above. They do not fit a redshift, identify a source class or estimate a survey-wide false-positive rate. Inspect the original files and the sensitivity tests before drawing physical conclusions.
