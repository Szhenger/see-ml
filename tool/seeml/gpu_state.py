"""The GPU's clock over an interval on macOS: IOReport's performance-state
residency, read without privileges, and the power state it ran under.

Why a benchmark row needs it (2026-12-11). Under Low Power Mode, on
battery, an Apple GPU kept busy is power-capped: on an M5 the SeeML runner
trained SmolLM-135M at P8/P9 (about 1.2 GHz) where the peak is 1.62 GHz,
and serialized profiles of the same plan ran at P13 — the 1.33 clock ratio
was the whole 1.32 gap between the pipelined step and the sum of its
kernels. A framework that leaves the GPU idle part of the time runs its
kernels at a higher clock under the same cap (compiled PyTorch MPS: P10 to
P13, about 1.45 GHz, in the same session), so a ratio between two rows that
load the GPU differently measures the cap as well as the code. A row that
carries its clock says which it measured.

What it reads. IOReport's "GPU Stats" group publishes the GPU's
performance-state residency (subgroup "GPU Performance States", channel
"GPUPH"): time per state, OFF / IDLE / DOWN and P1..Pn. A meter samples it
at start and stop; the reading is the share of time the GPU was active and,
over the active time, each state's share and the mean state. The states'
clocks come from the I/O registry's GPU frequency table ("voltage-states9":
(Hz, mV) pairs, state k at entry k) — undocumented, so it is best effort:
where it is missing or does not cover the states seen, the reading keeps
the state shares and says the clock is unknown. The power source and Low
Power Mode come from `pmset`.

Like tool/seeml/energy.py the readings are whole-SoC (another process on
the GPU is in them) and the meter never raises: elsewhere — Linux, a VM
without the group — it is unavailable and says why. Standard library only
(ctypes, subprocess): tier 0.
"""
import ctypes
import ctypes.util
import re
import struct
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

LIBRARIES: Sequence[str] = ("/usr/lib/libIOReport.dylib",
                            "/System/Library/PrivateFrameworks/IOReport.framework/IOReport")
GROUP, SUBGROUP, CHANNEL = "GPU Stats", "GPU Performance States", "GPUPH"
INACTIVE = ("OFF", "IDLE", "DOWN")
FREQUENCY_KEY = "voltage-states9"
_UTF8 = 0x08000100
Reading = Dict[str, Any]


def parse_frequencies(ioreg_text: str) -> Optional[List[float]]:
    """MHz per performance state, index k for Pk (P0 the off entry), from
    `ioreg -l -w0` text holding the GPU table; None where it is absent or
    malformed."""
    m = re.search(r'"%s" = <([0-9a-fA-F]+)>' % re.escape(FREQUENCY_KEY),
                  ioreg_text)
    if not m or len(m.group(1)) % 16:
        return None
    raw = bytes.fromhex(m.group(1))
    hz = [struct.unpack_from("<I", raw, i)[0] for i in range(0, len(raw), 8)]
    return [h / 1e6 for h in hz] if len(hz) > 1 and max(hz) > 0 else None


def parse_power(pmset_settings: str, pmset_batt: str) -> Dict[str, Any]:
    """{"low_power_mode": bool or None, "source": "AC" / "Battery" / None}
    from `pmset -g` and `pmset -g batt`."""
    lpm = re.search(r"^\s*lowpowermode\s+(\d+)", pmset_settings, re.M)
    src = re.search(r"Now drawing from '([^']+)'", pmset_batt)
    source = None
    if src:
        source = ("AC" if "AC" in src.group(1)
                  else "Battery" if "Battery" in src.group(1) else src.group(1))
    return {"low_power_mode": bool(int(lpm.group(1))) if lpm else None,
            "source": source}


def summarize(residency: Sequence[Tuple[str, int]],
              frequencies: Optional[Sequence[float]]) -> Reading:
    """The reading's measured part from one channel's (state, residency)
    pairs: the active share, each active state's share of the active time,
    the mean active state number and — given a table that covers them —
    the mean active clock and its fraction of the peak."""
    total = sum(v for _, v in residency)
    active = [(name, v) for name, v in residency
              if name not in INACTIVE and v > 0]
    act = sum(v for _, v in active)
    out: Reading = {"active_fraction": act / total if total else None,
                    "states": {name: v / act for name, v in active} if act else {},
                    "mean_active_state": None, "mean_active_mhz": None,
                    "peak_mhz": None, "clock_fraction": None}
    numbers = []
    for name, v in active:
        m = re.fullmatch(r"P(\d+)", name)
        if not m:
            return out  # a state not named Pk: no mean to take
        numbers.append((int(m.group(1)), v))
    if not numbers:
        return out
    out["mean_active_state"] = sum(k * v for k, v in numbers) / act
    if frequencies and max(k for k, _ in numbers) < len(frequencies):
        peak = max(frequencies)
        mean = sum(frequencies[k] * v for k, v in numbers) / act
        out.update(mean_active_mhz=mean, peak_mhz=peak,
                   clock_fraction=mean / peak if peak else None)
    return out


_FREQUENCIES: Dict[str, Optional[List[float]]] = {}


def frequencies() -> Optional[List[float]]:
    """The GPU frequency table, read from the I/O registry once a
    process (it does not change while one runs)."""
    if "table" not in _FREQUENCIES:
        _FREQUENCIES["table"] = parse_frequencies(_run(["ioreg", "-l", "-w0"]))
    return _FREQUENCIES["table"]


def merge(readings: Sequence[Reading]) -> Reading:
    """One row's GPU state from its runs' readings: the median of each
    measured figure over the runs that read one, the last run's power
    state; unavailable, with the first reason, where none did."""
    read = [r for r in readings if r.get("available")]
    if not read:
        reasons = [r.get("reason") for r in readings if r.get("reason")]
        return {"available": False, "reason": reasons[0] if reasons else None,
                "runs": len(readings)}

    def median(key: str) -> Optional[float]:
        values = sorted(float(r[key]) for r in read if r.get(key) is not None)
        if not values:
            return None
        n = len(values)
        return values[n // 2] if n % 2 else 0.5 * (values[n // 2 - 1] + values[n // 2])
    return {"available": True, "reason": None, "runs": len(readings),
            "active_fraction": median("active_fraction"),
            "mean_active_state": median("mean_active_state"),
            "mean_active_mhz": median("mean_active_mhz"),
            "peak_mhz": median("peak_mhz"),
            "clock_fraction": median("clock_fraction"),
            "power": read[-1].get("power")}


def _run(cmd: Sequence[str]) -> str:
    """The command's standard output as text; "" where it cannot be run.
    Decoded leniently: `ioreg -l` prints registry properties as they are,
    and one that is not UTF-8 must not cost the frequency table, whose own
    bytes are ASCII."""
    try:
        done = subprocess.run(list(cmd), capture_output=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.decode("utf-8", "replace")


class GpuStateMeter:
    """start() samples the residency; stop() samples again and returns
    {"available", "reason", "active_fraction", "states",
    "mean_active_state", "mean_active_mhz", "peak_mhz", "clock_fraction",
    "power": {"low_power_mode", "source"}}. Never raises."""

    def __init__(self, libraries: Sequence[str] = LIBRARIES) -> None:
        self._lib: Any = None
        self._start: Any = None
        self.reason: Optional[str] = None
        if sys.platform != "darwin":
            self.reason = f"no IOReport on {sys.platform}"
            return
        try:
            self._open(libraries)
        except (OSError, RuntimeError, AttributeError) as e:
            self._lib = None
            self.reason = f"IOReport GPU states unavailable: {e}"

    def _open(self, libraries: Sequence[str]) -> None:
        lib: Any = None
        for path in libraries:
            try:
                lib = ctypes.CDLL(path)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("libIOReport not found")
        cf: Any = ctypes.CDLL(ctypes.util.find_library("CoreFoundation"))
        p = ctypes.c_void_p
        cf.CFStringCreateWithCString.restype = p
        cf.CFStringCreateWithCString.argtypes = [p, ctypes.c_char_p, ctypes.c_uint32]
        cf.CFStringGetCString.restype = ctypes.c_bool
        cf.CFStringGetCString.argtypes = [p, ctypes.c_char_p, ctypes.c_long,
                                          ctypes.c_uint32]
        cf.CFDictionaryCreateMutableCopy.restype = p
        cf.CFDictionaryCreateMutableCopy.argtypes = [p, ctypes.c_long, p]
        cf.CFDictionaryGetValue.restype = p
        cf.CFDictionaryGetValue.argtypes = [p, p]
        cf.CFArrayGetCount.restype = ctypes.c_long
        cf.CFArrayGetCount.argtypes = [p]
        cf.CFArrayGetValueAtIndex.restype = p
        cf.CFArrayGetValueAtIndex.argtypes = [p, ctypes.c_long]
        cf.CFRelease.argtypes = [p]
        lib.IOReportCopyChannelsInGroup.restype = p
        lib.IOReportCopyChannelsInGroup.argtypes = [p, p, ctypes.c_uint64,
                                                    ctypes.c_uint64, ctypes.c_uint64]
        lib.IOReportCreateSubscription.restype = p
        lib.IOReportCreateSubscription.argtypes = [p, p, ctypes.POINTER(p),
                                                   ctypes.c_uint64, p]
        lib.IOReportCreateSamples.restype = p
        lib.IOReportCreateSamples.argtypes = [p, p, p]
        lib.IOReportCreateSamplesDelta.restype = p
        lib.IOReportCreateSamplesDelta.argtypes = [p, p, p]
        for name in ("IOReportChannelGetChannelName", "IOReportChannelGetSubGroup"):
            getattr(lib, name).restype = p
            getattr(lib, name).argtypes = [p]
        lib.IOReportStateGetCount.restype = ctypes.c_int32
        lib.IOReportStateGetCount.argtypes = [p]
        lib.IOReportStateGetNameForIndex.restype = p
        lib.IOReportStateGetNameForIndex.argtypes = [p, ctypes.c_int32]
        lib.IOReportStateGetResidency.restype = ctypes.c_int64
        lib.IOReportStateGetResidency.argtypes = [p, ctypes.c_int32]
        group = cf.CFStringCreateWithCString(None, GROUP.encode(), _UTF8)
        channels = lib.IOReportCopyChannelsInGroup(group, None, 0, 0, 0)
        cf.CFRelease(group)
        if not channels:
            raise RuntimeError(f"no '{GROUP}' channel group")
        wanted = cf.CFDictionaryCreateMutableCopy(None, 0, channels)
        subscribed = p()
        sub = lib.IOReportCreateSubscription(None, wanted, ctypes.byref(subscribed),
                                             0, None)
        if not sub or not subscribed.value:
            raise RuntimeError("subscription refused")
        self._lib, self._cf = lib, cf
        self._sub, self._channels = sub, subscribed.value
        self._key = cf.CFStringCreateWithCString(None, b"IOReportChannels", _UTF8)

    def _str(self, ref: Any) -> str:
        buf = ctypes.create_string_buffer(256)
        if ref and self._cf.CFStringGetCString(ref, buf, 256, _UTF8):
            return str(buf.value.decode("utf-8", "replace"))
        return "?"

    def _release(self, ref: Any) -> None:
        if ref:  # CFRelease(NULL) aborts the process
            self._cf.CFRelease(ref)

    @property
    def available(self) -> bool:
        return self._lib is not None

    def start(self) -> "GpuStateMeter":
        if self._lib is not None:
            self._release(self._start)
            self._start = self._lib.IOReportCreateSamples(self._sub, self._channels,
                                                          None)
        return self

    def stop(self) -> Reading:
        try:
            return self._read()
        except Exception as e:  # the contract: a probe never fails its run
            self._start = None
            return {"available": False,
                    "reason": f"the GPU state probe failed: {type(e).__name__}: {e}",
                    **summarize([], None),
                    "power": {"low_power_mode": None, "source": None}}

    def _read(self) -> Reading:
        out: Reading = {"available": False, "reason": self.reason,
                        **summarize([], None),
                        "power": parse_power(_run(["pmset", "-g"]),
                                             _run(["pmset", "-g", "batt"]))
                        if sys.platform == "darwin" else
                        {"low_power_mode": None, "source": None}}
        if self._lib is None or self._start is None:
            out["reason"] = out["reason"] or "meter not started"
            return out
        start, self._start = self._start, None
        end = self._lib.IOReportCreateSamples(self._sub, self._channels, None)
        delta = (self._lib.IOReportCreateSamplesDelta(start, end, None)
                 if end else None)
        rows = self._cf.CFDictionaryGetValue(delta, self._key) if delta else None
        residency: List[Tuple[str, int]] = []
        for i in range(int(self._cf.CFArrayGetCount(rows)) if rows else 0):
            row = self._cf.CFArrayGetValueAtIndex(rows, i)
            if (self._str(self._lib.IOReportChannelGetSubGroup(row)) != SUBGROUP
                    or self._str(self._lib.IOReportChannelGetChannelName(row))
                    != CHANNEL):
                continue
            residency = [(self._str(self._lib.IOReportStateGetNameForIndex(row, k)),
                          int(self._lib.IOReportStateGetResidency(row, k)))
                         for k in range(int(self._lib.IOReportStateGetCount(row)))]
            break
        for ref in (delta, end, start):
            self._release(ref)
        if not residency:
            out["reason"] = f"no '{SUBGROUP}' / {CHANNEL} channel in the samples"
            return out
        out.update(summarize(residency, frequencies()))
        out["available"] = True
        out["reason"] = (None if out["mean_active_mhz"] is not None else
                         f"no GPU frequency table ({FREQUENCY_KEY}) covering the "
                         "states seen: the clock is unknown, the state shares are not")
        return out


def describe(reading: Reading) -> Optional[str]:
    """One line for a log: the clock and the power state, or None where the
    meter read nothing."""
    if not reading.get("available"):
        return None
    power = reading.get("power") or {}
    where = ", ".join(x for x in (
        {"AC": "on AC power", "Battery": "on battery"}.get(str(power.get("source")), ""),
        "Low Power Mode on" if power.get("low_power_mode") else "") if x)
    if reading.get("mean_active_mhz") is not None:
        clock = (f"GPU at {reading['mean_active_mhz']:.0f} of "
                 f"{reading['peak_mhz']:.0f} MHz "
                 f"({100 * reading['clock_fraction']:.0f} % of peak) while active")
    elif reading.get("mean_active_state") is not None:
        clock = f"GPU at mean state P{reading['mean_active_state']:.1f} while active"
    else:  # states the OS does not number: shares, no clock and no mean
        clock = "GPU clock unknown while active"
    active = reading.get("active_fraction")
    return (clock + (f", active {100 * active:.0f} % of the window" if active is not None
                     else "") + (f"; {where}" if where else ""))
