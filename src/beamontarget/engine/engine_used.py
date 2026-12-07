# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""Which engine actually ran the last simulation (for the TIMING line).

The optional engines record their label here when they run to completion;
after a fallback nothing is recorded, so the default CPU label is reported.
"""
_used = None


def reset():
    global _used
    _used = None


def record(label):
    global _used
    _used = str(label)


def label(default):
    return _used or default
