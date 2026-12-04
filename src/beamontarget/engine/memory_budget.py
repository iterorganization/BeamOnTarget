# SPDX-FileCopyrightText: 2025-2026 ITER Organization
# SPDX-License-Identifier: LGPL-3.0-only
#
# This file is part of BeamOnTarget. See LICENSE (GNU LGPL v3) and GPLv3.txt.
"""
Choose how many EM batches to run at once from the memory they need and the
memory the machine has free.

Peak memory of one EM batch was measured on the beamline example
(1 worker, 250 k and 500 k particles, BVH checkpoint every 5/10/20/40 steps):

    peak bytes per particle ~= 950 + 340 * S

where S is the number of EM steps between BVH checkpoints (all EM_MAX_STEPS
when checkpoints are off). The 340 B per step is the 76-byte trajectory
segment plus the temporaries of the BVH pass that consumes it. A batch that
is only queued holds its particle data, ~90 B per particle.

The estimate is for a batch at its peak; batches running side by side rarely
peak together, so it errs on the safe side.
"""
import ctypes
import os
import sys

EM_BYTES_PER_PARTICLE_BASE = 950
EM_BYTES_PER_PARTICLE_PER_STEP = 340
QUEUED_BYTES_PER_PARTICLE = 90
SAFETY_FACTOR = 1.15            # spread between platforms / numpy builds
RESERVE_FRACTION = 0.10         # leave this share of total RAM to the OS and other programs
RESERVE_MIN_BYTES = 2 * 1024**3


def memory_info():
    """Return (available_bytes, total_bytes) of physical memory, or (None, None)."""
    try:
        import psutil  # optional
        vm = psutil.virtual_memory()
        return int(vm.available), int(vm.total)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return int(stat.ullAvailPhys), int(stat.ullTotalPhys)
        except Exception:
            pass
        return None, None
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                key, value = line.split(":", 1)
                info[key] = int(value.split()[0]) * 1024
        return info.get("MemAvailable"), info.get("MemTotal")
    except Exception:
        pass
    try:  # other POSIX (macOS): free pages only, a lower bound
        page = os.sysconf("SC_PAGE_SIZE")
        return os.sysconf("SC_AVPHYS_PAGES") * page, os.sysconf("SC_PHYS_PAGES") * page
    except Exception:
        return None, None


def reserve_bytes(total_bytes):
    return max(RESERVE_MIN_BYTES, int(RESERVE_FRACTION * (total_bytes or 0)))


def em_batch_peak_bytes(particle_batch_size, em_step_length_m, em_max_steps,
                        bvh_checkpoint_steps):
    """Estimated peak memory of one running EM batch, in bytes."""
    steps_held = int(bvh_checkpoint_steps) if bvh_checkpoint_steps else int(em_max_steps)
    per_particle = EM_BYTES_PER_PARTICLE_BASE + EM_BYTES_PER_PARTICLE_PER_STEP * max(1, steps_held)
    return int(SAFETY_FACTOR * per_particle * int(particle_batch_size))


def choose_em_workers(n_jobs, total_batches, particle_batch_size, em_step_length_m,
                      em_max_steps, bvh_checkpoint_steps):
    """Return (workers, per_batch_bytes, message).

    workers never exceeds n_jobs or the number of batches, and is at least 1.
    """
    upper = max(1, min(int(n_jobs), max(int(total_batches), 1)))
    per_batch = em_batch_peak_bytes(particle_batch_size, em_step_length_m, em_max_steps,
                                    bvh_checkpoint_steps)
    # A running batch plus the one queued behind it.
    per_worker = per_batch + int(QUEUED_BYTES_PER_PARTICLE * int(particle_batch_size))
    available, total = memory_info()
    gb = 1024**3
    if available is None:
        return upper, per_batch, (f"  - Memory: could not read free RAM; running {upper} batch(es) at once "
                                  f"(~{per_batch / gb:.1f} GB each at peak).")
    usable = available - reserve_bytes(total)
    by_memory = max(1, usable // per_worker) if usable > 0 else 1
    workers = int(min(upper, by_memory))
    msg = (f"  - Memory: ~{per_batch / gb:.1f} GB per batch at peak, {available / gb:.1f} GB free of "
           f"{total / gb:.1f} GB (keeping {reserve_bytes(total) / gb:.1f} GB for the system) "
           f"-> {workers} batch(es) at once")
    if workers < upper:
        per_particle = per_worker / max(1, int(particle_batch_size))
        fit = int(max(usable, 0) / (upper * per_particle)) if usable > 0 else 0
        msg += (f" instead of {upper}, limited by memory.\n"
                f"    To use {upper} cores, lower PARTICLE_BATCH_SIZE to about {fit:,} "
                f"(or shorten EM_BVH_CHECKPOINT_DISTANCE_M).")
        if usable < per_worker:
            msg += "\n    WARNING: even one batch may not fit in free memory."
    else:
        msg += "."
    return workers, per_batch, msg


def memory_is_tight(per_batch_bytes):
    """True when starting one more batch could push the machine into swap."""
    available, total = memory_info()
    if available is None:
        return False
    return available - per_batch_bytes < reserve_bytes(total)
