# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
import os
import sys

# Run the GPU kernels on Warp's CPU device unless told otherwise (no GPU needed),
# and let test modules import each other's helpers.
os.environ.setdefault("BEAMONTARGET_WARP_DEVICE", "cpu")
sys.path.insert(0, os.path.dirname(__file__))
