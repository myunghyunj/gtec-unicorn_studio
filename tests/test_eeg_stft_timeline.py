"""A historical STFT pixel must retain its time, frequency and power on redraw."""

import unittest

import numpy as np

from eeg_spectrum import short_time_psd


class SpectrogramTimelineTest(unittest.TestCase):
    def test_overlapping_views_retain_the_same_measured_columns(self):
        fs = 250
        n = 500
        ticks = np.arange(3100)
        freq = np.where(ticks < 1500, 10., 24.)
        wave = np.sin(2 * np.pi * np.cumsum(freq) / fs)
        wave[2000] = np.nan

        def snapshot(start, stop):
            centers, bins, power, hop = short_time_psd(
                wave[start:stop], n, fs, last_sample=stop - 1, overlap=15/16)
            self.assertEqual(hop, 31 / fs)
            absolute = np.rint(centers * fs + stop - 1 - (n - 1) / 2).astype(int)
            self.assertTrue(np.all(absolute % 31 == 0))
            return absolute, bins, power

        left, bins, a = snapshot(108, 2760)
        right, _, b = snapshot(347, 2991)
        starts, i, j = np.intersect1d(left, right, return_indices=True)
        self.assertGreater(len(starts), 40)
        np.testing.assert_equal(a[i], b[j])
        late = b[right > 2000]
        self.assertTrue(np.all(bins[late.argmax(axis=1)] == 24))
        early = i[starts + n < 1500]
        self.assertTrue(np.all(bins[a[early].argmax(axis=1)] == 10))
        self.assertTrue(np.isnan(a[i[(starts <= 2000) & (starts + n > 2000)]]).all())

    def test_waits_for_a_complete_aligned_window(self):
        centers, freq, power, _ = short_time_psd(np.ones(500), 500, 250,
                                                  last_sample=500, overlap=15/16)
        self.assertEqual(len(centers), 0)
        self.assertEqual(power.shape, (0, len(freq)))
