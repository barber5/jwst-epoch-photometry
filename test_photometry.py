"""Offline checks using synthetic observations. Run with python -m unittest."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

from apertures import patches, photometer, source, stack, summarize, weights
from download import get_bytes, read_rows
from registration import centroid
from spectra import measure


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.z = np.full((31, 31), 15.0)
        self.dq = np.zeros_like(self.z, dtype=np.uint32)
        self.xy = np.array([[15.31, 14.7]])

    def test_aperture_area_and_profile(self):
        _, _, x, y = patches(self.z, self.dq, self.xy)
        self.assertAlmostEqual(weights(x, y, 2).sum(), np.pi * 4, delta=0.04)
        self.assertAlmostEqual(source(x, y, 1.0).sum(), 1.0, places=10)

    def test_injection_and_sky_offset(self):
        base = patches(self.z, self.dq, self.xy)
        flux, valid = photometer(base, 0.063)
        self.assertAlmostEqual(flux[0], 0)
        self.assertAlmostEqual(valid[0], 1)
        injected = photometer(base, 0.063, inject=6)[0][0]
        self.assertTrue(4.4 < injected < 4.9)
        shifted = patches(self.z + 100, self.dq, self.xy)
        self.assertAlmostEqual(photometer(shifted, 0.063, inject=6)[0][0], injected)

    def test_masks_and_edges(self):
        self.dq[15, 15] = 4
        data = patches(self.z, self.dq, self.xy)
        self.assertTrue(np.isnan(photometer(data, 0.063, strict=True)[0][0]))
        self.assertTrue(np.isfinite(photometer(data, 0.063)[0][0]))
        edge = patches(self.z, self.dq, np.array([[0.0, 0.0]]))
        self.assertTrue(np.isnan(photometer(edge, 0.063)[0][0]))

    def test_registration(self):
        y, x = np.indices(self.z.shape)
        signal = 20 * np.exp(-0.5 * ((x - 15.31) ** 2 + (y - 14.7) ** 2))
        noisy = signal + np.random.default_rng(5).normal(0, 0.04, self.z.shape)
        np.testing.assert_allclose(
            centroid(noisy, 15, 15, 1.6, 8), self.xy[0], atol=0.025
        )

    def test_matching_coverage(self):
        a = np.array(
            [[1.0, 0.0, np.nan, 1.0], [5.0, 2.0, 1.0, np.nan], [np.nan, 90.0, 3.0, 4.0]]
        )
        result = stack(a, np.array([3.0, 1.0, 9.0]))
        np.testing.assert_allclose(result, [2.0, 0.5, np.nan, 1.0], equal_nan=True)
        self.assertEqual(summarize(result)["n_sky"], 2)

    def test_unsigned_quality_bits(self):
        raw = np.array([-32768, -32764, 0, 32767], dtype=">i4")
        hdr = {"BITPIX": 32, "NAXIS1": 2, "BZERO": 2**31}
        with patch("download.get_bytes", return_value=raw.tobytes()):
            result = read_rows("unused", 0, hdr, 0, 0, 2)
        np.testing.assert_equal(result.ravel(), raw.astype(np.int64) + 2**31)
        with self.assertRaises(ValueError):
            get_bytes("../other", 0, 2)

    def test_spectrum(self):
        cols = [
            fits.Column(name=k, array=a, format=fmt, unit=unit)
            for k, a, fmt, unit in [
                ("WAVELENGTH", np.arange(10) + 0.5, "D", "um"),
                ("FLUX", np.array([1.0] * 9 + [500.0]) * 1e-9, "D", "Jy"),
                ("FLUX_ERROR", np.ones(10) * 1e-9, "D", "Jy"),
                ("DQ", np.array([0] * 9 + [1]), "J", None),
            ]
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.fits"
            fits.BinTableHDU.from_columns(cols, name="EXTRACT1D").writeto(path)
            result = measure(path, 0, 10, 5)
            self.assertEqual(result["n_samples"], 9)
            self.assertAlmostEqual(result["mean_nJy"], 1.0)
            self.assertAlmostEqual(result["jackknife_nJy"], 0.0)
            with self.assertRaises(ValueError):
                measure(path, 0, 10, 10)


if __name__ == "__main__":
    unittest.main()
