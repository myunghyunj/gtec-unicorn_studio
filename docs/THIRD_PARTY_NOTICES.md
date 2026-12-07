# Third-Party Notices

This project's own source code is licensed under the MIT License (see [LICENSE](../LICENSE)). It interoperates with or incorporates notices from the following third-party components:

## 1. g.tec g.Pype SDK and Unicorn Hybrid Black Driver (Not Redistributed)

**gtec-Unicorn Studio** (`https://github.com/myunghyunj/gtec-unicorn_studio`) is an independent, unofficial community project and is not affiliated with or endorsed by g.tec medical engineering GmbH. It contains original studio/viewer, `.gteg` archive, DSP, and plugin SDK source code only—it does **not** bundle or redistribute g.tec vendor libraries.

Users install `gpype` and `gtec-unicorn` directly from PyPI under g.tec's **Non-Commercial License (GNCL)**:
- g.Pype v4.2.0 GNCL License: https://github.com/gtec-neurotechnology/gpype/blob/v4.2.0/LICENSE-GNCL.txt
- Unicorn driver metadata (`gtec-unicorn 2.0.0`): https://pypi.org/project/gtec-unicorn/2.0.0/

## 2. Parula Colormap Approximation (`eeg_colormaps.py`)

The 256-entry Parula lookup table in `eeg_colormaps.py` is derived from OpenCV (`modules/imgproc/src/colormap.cpp`) under the **3-Clause BSD License**. Full copyright and license terms are preserved inline in `eeg_colormaps.py`.
