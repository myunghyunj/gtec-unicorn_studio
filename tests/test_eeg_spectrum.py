"""Spectral normalization, band conventions and packet-gap regressions."""

import unittest

import numpy as np

from eeg_detail import (
    GPYPE_BANDS, UNICORN_BANDS, band_powers, density_db, periodograms, short_time_psd,
    visible_peak,
)


class SpectrumTests(unittest.TestCase):
    def test_one_sided_total_power_at_odd_and_even_lengths(self):
        for n in (499, 500):
            t = np.arange(n)
            samples = 25000 + 20 * np.sin(2 * np.pi * 20 * t / n)
            freq, density = periodograms(samples, 250)
            self.assertEqual(np.argmax(density), 20)
            self.assertAlmostEqual(density.sum() * freq[1], 200.)

    def test_beta_subdivision_and_frequency_boundary(self):
        freq = np.arange(126, dtype=float)
        density = np.zeros(len(freq))
        density[12] = 2
        self.assertEqual(band_powers(freq, density, UNICORN_BANDS), [0, 0, 0, 2, 0, 0, 0])
        self.assertEqual(band_powers(freq, density, GPYPE_BANDS), [0, 0, 2, 0, 0])

    def test_gap_invalidates_only_overlapping_stft_windows(self):
        data = np.ones(1000)
        data[248] = np.nan
        centers, _, density, hop = short_time_psd(data, 200, 250)
        frame_starts = np.arange(0, 801, 50)
        invalid = (frame_starts <= 248) & (frame_starts + 200 > 248)
        np.testing.assert_array_equal(np.isnan(density).all(axis=1), invalid)
        self.assertTrue((density[~invalid] == 0).all())
        self.assertEqual(hop, .2)
        self.assertAlmostEqual(centers[-1], -.398)

    def test_nyquist_bin_keeps_single_sided_weight(self):
        n = 500
        freq, density = periodograms((-1.) ** np.arange(n), 250)
        self.assertEqual(freq[-1], 125.)
        self.assertAlmostEqual(freq[1] * sum(density), 1.)

    def test_peak_changes_with_selected_frequency_range(self):
        freq = np.arange(126)
        density = np.zeros(126)
        density[[0, 10, 60]] = [1000., 10., 100.]
        self.assertEqual(visible_peak(freq, density, 50), 10)
        self.assertEqual(visible_peak(freq, density, 125), 60)
        self.assertEqual(density_db(density)[60], 20.)

    def test_zero_power_gap_and_minimum_window(self):
        freq, power = periodograms([3., 3.], 250)
        np.testing.assert_array_equal(freq, [0, 125])
        self.assertTrue(np.isnan(density_db(power)).all())
        self.assertIsNone(visible_peak(freq, power, 125))
        freq, power = periodograms([1., np.nan], 250)
        self.assertIsNone(visible_peak(freq, power, 50))

    def test_periodograms_and_short_time_psd_validate_inputs(self):
        for bad_rate in (0, -100, np.nan, np.inf, -np.inf, True, False):
            with self.subTest(fn="periodograms", bad_rate=bad_rate):
                with self.assertRaises(ValueError):
                    periodograms([1., 2., 3., 4.], bad_rate)
            with self.subTest(fn="short_time_psd", bad_rate=bad_rate):
                with self.assertRaises(ValueError):
                    short_time_psd(np.ones(16), 4, bad_rate)

        with self.assertRaises(ValueError):
            periodograms(5.0, 250)
        with self.assertRaises(ValueError):
            periodograms([1.0], 250)

        for bad_n in (0, 1, -4, 4.0, 4.5, True, False):
            with self.subTest(bad_n=bad_n):
                with self.assertRaises(ValueError):
                    short_time_psd(np.ones(16), bad_n, 250)

        for bad_overlap in (-0.1, 1.0, 1.5, np.nan, np.inf, True):
            with self.subTest(bad_overlap=bad_overlap):
                with self.assertRaises(ValueError):
                    short_time_psd(np.ones(16), 4, 250, overlap=bad_overlap)

        for bad_last in (1.5, 10.0, True, False, "10"):
            with self.subTest(bad_last=bad_last):
                with self.assertRaises(ValueError):
                    short_time_psd(np.ones(16), 4, 250, last_sample=bad_last)

        for bad_samples in (1.0, np.ones((4, 4))):
            with self.subTest(ndim=np.asarray(bad_samples).ndim):
                with self.assertRaises(ValueError):
                    short_time_psd(bad_samples, 4, 250)

        # NumPy integral scalars remain valid for n and last_sample.
        centers, freq, density, hop = short_time_psd(
            np.ones(32), np.int64(8), 250, last_sample=np.int64(31),
        )
        self.assertGreater(len(centers), 0)
        self.assertEqual(density.shape[1], len(freq))
        self.assertGreater(hop, 0)


if __name__ == "__main__":
    unittest.main()
