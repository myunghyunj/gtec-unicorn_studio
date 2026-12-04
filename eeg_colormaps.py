"""Color maps for the time–frequency plot and its power-density scale."""

import re
from io import StringIO
from pathlib import Path

import numpy as np
import pyqtgraph as pg


MATLAB_JET_MAP = "MATLAB · Jet (Spectrum)"
PARULA_SPECTROGRAM_MAP = "MATLAB · Parula (approx.)"
DEFAULT_SPECTROGRAM_MAP = MATLAB_JET_MAP
EXACT_MATLAB_MAP = "MATLAB · Imported RGB"
SPECTROGRAM_MAPS = (DEFAULT_SPECTROGRAM_MAP, PARULA_SPECTROGRAM_MAP, "Viridis", "Intan")
_MAX_CSV_BYTES = 1024 * 1024
_MAX_COLOR_ROWS = 4096
_HEX_RGB = re.compile(r"#[0-9a-fA-F]{6}")


def _matlab_jet_rgb(m: int = 256) -> np.ndarray:
    """Exact 256-level piecewise-linear RGB table matching standard MATLAB `jet(m)`."""
    n = int(np.ceil(m / 4))
    ramp = np.arange(1, n + 1, dtype=np.float64) / n
    u = np.concatenate((ramp, np.ones(n - 1, dtype=np.float64), ramp[::-1]))
    g_idx = int(np.ceil(n / 2)) - int(m % 4 == 1) + np.arange(len(u))
    r_idx = g_idx + n
    b_idx = g_idx - n
    table = np.zeros((m, 3), dtype=np.float64)
    r_mask = (r_idx >= 0) & (r_idx < m)
    g_mask = (g_idx >= 0) & (g_idx < m)
    b_mask = (b_idx >= 0) & (b_idx < m)
    table[r_idx[r_mask], 0] = u[r_mask]
    table[g_idx[g_mask], 1] = u[g_mask]
    table[b_idx[b_mask], 2] = u[b_mask]
    return np.floor(255.0 * table + 0.5).astype(np.uint8)


_JET_RGB = tuple(tuple(int(c) for c in row) for row in _matlab_jet_rgb(256))

# OpenCV 3.4.0's nine-stop approximation of MATLAB Parula, in 8-bit RGB.
# https://github.com/opencv/opencv/blob/3.4.0/modules/imgproc/src/colormap.cpp
# The OpenCV license and its file-specific notice are reproduced below.
_PARULA_RGB = (
    (53, 42, 135), (3, 99, 225), (20, 133, 212),
    (6, 167, 198), (56, 185, 158), (146, 191, 115),
    (217, 186, 86), (252, 206, 46), (249, 251, 14),
)

# Independently specified RGB stops following the RHX spectrogram color scale.
# https://github.com/Intan-Technologies/Intan-RHX/blob/main/GUI/Widgets/plotutilities.cpp
_INTAN_STOPS = (
    (0.00, "#40004d"), (0.10, "#5900a6"), (0.20, "#2a00ff"),
    (0.22, "#0000ff"), (0.35, "#00ffff"), (0.48, "#00ff00"),
    (0.61, "#ffff00"), (0.68, "#ff8200"), (0.75, "#ff0017"),
    (1.00, "#ffffff"),
)


def load_matlab_rgb_csv(path: str | Path) -> tuple[str, ...]:
    """Load a MATLAB writematrix RGB table as 8-bit sRGB colors for QSettings."""
    source = Path(path)
    if not source.is_file():
        raise ValueError("Select a regular RGB CSV file.")
    with source.open("rb") as stream:
        data = stream.read(_MAX_CSV_BYTES + 1)
    if len(data) > _MAX_CSV_BYTES:
        raise ValueError("The RGB CSV must be at most 1 MiB.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Use UTF-8 comma-separated numeric RGB values without a header.") from exc
    if not text.strip():
        raise ValueError("The RGB CSV is empty.")
    try:
        table = np.loadtxt(
            StringIO(text), delimiter=",", comments=None, ndmin=2,
            max_rows=_MAX_COLOR_ROWS + 1,
        )
    except ValueError as exc:
        raise ValueError("Use comma-separated numeric RGB values without a header.") from exc
    if table.shape[1] != 3 or not 2 <= len(table) <= _MAX_COLOR_ROWS:
        raise ValueError("The RGB CSV must have 2–4096 rows and exactly three columns.")
    if not np.isfinite(table).all() or np.any((table < 0) | (table > 1)):
        raise ValueError("Every RGB value must be a finite number between 0 and 1.")
    rgb = np.floor(255 * table + 0.5).astype(np.uint8)
    return tuple("#" + row.tobytes().hex() for row in rgb)


def valid_matlab_rgb(colors: object) -> bool:
    """Validate a saved palette before offering it in the chooser."""
    return (
        isinstance(colors, (list, tuple))
        and 2 <= len(colors) <= _MAX_COLOR_ROWS
        and all(isinstance(color, str) and _HEX_RGB.fullmatch(color) for color in colors)
    )


def spectrogram_colormap(
    name: str, *, matlab_rgb: tuple[str, ...] | list[str] | None = None,
) -> pg.ColorMap:
    """Return the same normalized low-to-high mapping for images and legends."""
    if name in (MATLAB_JET_MAP, "MATLAB · Jet", "Jet", "Jet (Spectrum)"):
        return pg.ColorMap(None, _JET_RGB, name=MATLAB_JET_MAP)
    if name in (PARULA_SPECTROGRAM_MAP, "MATLAB · Parula"):
        return pg.ColorMap(None, _PARULA_RGB, name=PARULA_SPECTROGRAM_MAP)
    if name == EXACT_MATLAB_MAP:
        if not valid_matlab_rgb(matlab_rgb):
            raise ValueError("Import a valid MATLAB RGB table to use this color map.")
        return pg.ColorMap(None, matlab_rgb, name=name)
    if name == "Intan":
        positions, colors = zip(*_INTAN_STOPS)
        return pg.ColorMap(positions, colors, name=name)
    if name == "Viridis":
        cmap = pg.colormap.get("viridis", skipCache=True)
        if cmap is None:
            raise ValueError("Viridis color map is unavailable.")
        return cmap
    raise ValueError(f"Unknown spectrogram color map: {name!r}")


# Third-party notice for the Parula palette
#
# Copyright (c) 2011. Philipp Wagner <bytefish[at]gmx[dot]de>.
# Released to public domain under terms of the BSD Simplified license.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#   * Redistributions of source code must retain the above copyright
#     notice, this list of conditions and the following disclaimer.
#   * Redistributions in binary form must reproduce the above copyright
#     notice, this list of conditions and the following disclaimer in the
#     documentation and/or other materials provided with the distribution.
#   * Neither the name of the organization nor the names of its contributors
#     may be used to endorse or promote products derived from this software
#     without specific prior written permission.
#
# See <http://www.opensource.org/licenses/bsd-license>
#
# For Open Source Computer Vision Library (3-clause BSD License)
# Copyright (C) 2000-2016, Intel Corporation, all rights reserved.
# Copyright (C) 2009-2011, Willow Garage Inc., all rights reserved.
# Copyright (C) 2009-2016, NVIDIA Corporation, all rights reserved.
# Copyright (C) 2010-2013, Advanced Micro Devices, Inc., all rights reserved.
# Copyright (C) 2015-2016, OpenCV Foundation, all rights reserved.
# Copyright (C) 2015-2016, Itseez Inc., all rights reserved.
# Third party copyrights are property of their respective owners.
#
# Redistribution and use in source and binary forms, with or without modification,
# are permitted provided that the following conditions are met:
#
#   * Redistributions of source code must retain the above copyright notice,
#     this list of conditions and the following disclaimer.
#   * Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#   * Neither the names of the copyright holders nor the names of the contributors
#     may be used to endorse or promote products derived from this software
#     without specific prior written permission.
#
# This software is provided by the copyright holders and contributors "as is" and
# any express or implied warranties, including, but not limited to, the implied
# warranties of merchantability and fitness for a particular purpose are disclaimed.
# In no event shall copyright holders or contributors be liable for any direct,
# indirect, incidental, special, exemplary, or consequential damages
# (including, but not limited to, procurement of substitute goods or services;
# loss of use, data, or profits; or business interruption) however caused
# and on any theory of liability, whether in contract, strict liability,
# or tort (including negligence or otherwise) arising in any way out of
# the use of this software, even if advised of the possibility of such damage.
