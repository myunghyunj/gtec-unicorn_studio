import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pyqtgraph as pg

from eeg_colormaps import (
    DEFAULT_SPECTROGRAM_MAP, EXACT_MATLAB_MAP, MATLAB_JET_MAP,
    PARULA_SPECTROGRAM_MAP, SPECTROGRAM_MAPS,
    load_matlab_rgb_csv, spectrogram_colormap, valid_matlab_rgb,
)


class SpectrogramColorTests(unittest.TestCase):
    def test_default_parula_keeps_dark_low_power_and_yellow_high_power(self):
        self.assertEqual(SPECTROGRAM_MAPS[0], DEFAULT_SPECTROGRAM_MAP)
        self.assertEqual(DEFAULT_SPECTROGRAM_MAP, MATLAB_JET_MAP)
        # Verify all 256 entries against the independent MATLAB jet(256) piecewise-linear definition
        jet_256 = spectrogram_colormap(DEFAULT_SPECTROGRAM_MAP).getLookupTable(
            nPts=256, alpha=False,
        )
        k = np.arange(256, dtype=np.float64)
        ref_r = np.clip(np.minimum((k - 95.0) / 64.0, (287.0 - k) / 64.0), 0.0, 1.0)
        ref_g = np.clip(np.minimum((k - 31.0) / 64.0, (223.0 - k) / 64.0), 0.0, 1.0)
        ref_b = np.clip(np.minimum((k + 33.0) / 64.0, (159.0 - k) / 64.0), 0.0, 1.0)
        expected_jet_256 = np.floor(255.0 * np.column_stack((ref_r, ref_g, ref_b)) + 0.5).astype(np.uint8)
        np.testing.assert_array_equal(jet_256, expected_jet_256)
        parula_colors = spectrogram_colormap(PARULA_SPECTROGRAM_MAP).getLookupTable(
            nPts=9, alpha=False,
        )
        np.testing.assert_array_equal(parula_colors[[0, 4, 8]], [
            [53, 42, 135], [56, 185, 158], [249, 251, 14],
        ])

    def test_intan_ramp_goes_through_cyan_green_and_red_to_white(self):
        colors = spectrogram_colormap("Intan").map([.35, .48, .75, 1.], mode="byte")
        np.testing.assert_array_equal(colors[:, :3], [
            [0, 255, 255], [0, 255, 0], [255, 0, 23], [255, 255, 255],
        ])

    def test_color_scales_remain_distinct_and_fully_opaque(self):
        tables = []
        for name in SPECTROGRAM_MAPS:
            lut = spectrogram_colormap(name).getLookupTable(nPts=256, alpha=True)
            self.assertEqual(lut.shape, (256, 4))
            self.assertTrue((lut[:, 3] == 255).all())
            tables.append(lut.tobytes())
        self.assertEqual(len(set(tables)), len(SPECTROGRAM_MAPS))

    def test_matlab_csv_round_trips_into_the_plot_at_8_bit_precision(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "palette.csv"
            source.write_text("0,0.5,1\n1,0.125,2.5e-1\n1,1,0\n", encoding="utf-8-sig")
            colors = load_matlab_rgb_csv(source)
        self.assertEqual(colors, ("#0080ff", "#ff2040", "#ffff00"))
        self.assertTrue(valid_matlab_rgb(list(colors)))
        lut = spectrogram_colormap(EXACT_MATLAB_MAP, matlab_rgb=list(colors)).getLookupTable(
            nPts=3, alpha=False,
        )
        np.testing.assert_array_equal(lut, [[0, 128, 255], [255, 32, 64], [255, 255, 0]])

    def test_matlab_import_rejects_malformed_and_oversize_tables(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "palette.csv"
            for case, content in {
                "empty": "", "one row": "0,0,0", "four columns": "0,0,0,0\n1,1,1,1",
                "too many rows": "0,0,0\n" * 4097, "header": "R,G,B\n0,0,0",
                "NaN": "0,0,0\n1,nan,1", "infinity": "0,0,0\ninf,1,1",
                "complex": "0,0,0\n1+2j,1,1", "outside range": "-.01,0,0\n1,1,1",
                "expression": "0,0,0\n1/2,1,1", "too large": " " * (1024 * 1024 + 1),
            }.items():
                with self.subTest(case=case):
                    source.write_text(content)
                    with self.assertRaises(ValueError):
                        load_matlab_rgb_csv(source)

    def test_corrupt_saved_matlab_values_are_rejected(self):
        self.assertNotIn(EXACT_MATLAB_MAP, SPECTROGRAM_MAPS)
        for invalid in (None, "blue", [], ["#000000"], ["#ffffff", "#abcdzz"],
                        ["#000000", "red"], [0, "#000000"], ["#123456"] * 4097):
            self.assertFalse(valid_matlab_rgb(invalid))
            with self.assertRaises(ValueError):
                spectrogram_colormap(EXACT_MATLAB_MAP, matlab_rgb=invalid)

    def test_bom_only_and_invalid_utf8_csv_raise_clean_value_error_without_warnings(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "palette.csv"
            for payload in (b"\xef\xbb\xbf", b"\xef\xbb\xbf  \r\n\t "):
                source.write_bytes(payload)
                with warnings.catch_warnings():
                    warnings.simplefilter("error")
                    with self.assertRaisesRegex(ValueError, r"(?i)empty"):
                        load_matlab_rgb_csv(source)
            source.write_bytes(b"\xff\xfe\x00\x80")
            with self.assertRaises(ValueError):
                load_matlab_rgb_csv(source)

    def test_viridis_skips_cache_and_rejects_missing_colormap(self):
        first = spectrogram_colormap("Viridis")
        second = spectrogram_colormap("Viridis")
        self.assertIsNot(first, second)
        with patch.object(pg.colormap, "get", return_value=None) as mocked_get:
            with self.assertRaises(ValueError):
                spectrogram_colormap("Viridis")
        mocked_get.assert_called_once_with("viridis", skipCache=True)
