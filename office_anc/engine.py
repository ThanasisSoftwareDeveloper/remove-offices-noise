"""Real-time audio: microphone in, anti-noise out, through PortAudio."""

from __future__ import annotations

import sys
import time
from typing import Callable

import numpy as np
import sounddevice as sd

from .config import Config
from .dsp import CalibrationSession, Decimator, Interpolator, LatencyProbe

PREFERRED_HOSTAPI = "WASAPI"  # lowest latency of the standard Windows audio APIs


def _hostapi() -> tuple[int, dict]:
    apis = sd.query_hostapis()
    for i, api in enumerate(apis):
        if PREFERRED_HOSTAPI in api["name"]:
            return i, api
    i = sd.default.hostapi
    return i, apis[i]


def list_devices() -> str:
    api_index, api = _hostapi()
    lines = [f"Audio devices ({api['name']}):", ""]
    for i, dev in enumerate(sd.query_devices()):
        if dev["hostapi"] != api_index:
            continue
        kind = []
        if dev["max_input_channels"]:
            kind.append("microphone")
        if dev["max_output_channels"]:
            kind.append("output")
        marks = []
        if i == api["default_input_device"]:
            marks.append("default input")
        if i == api["default_output_device"]:
            marks.append("default output")
        mark = f"  <- {', '.join(marks)}" if marks else ""
        lines.append(f"  [{i:2d}] {dev['name']}  ({'/'.join(kind)}, "
                     f"{int(dev['default_samplerate'])} Hz){mark}")
    lines += ["", "Choose with --in / --out, giving the number or part of the name."]
    return "\n".join(lines)


def resolve_device(spec: str | int | None, kind: str) -> int:
    """Device index from a number, a name fragment, or None for the default."""
    api_index, api = _hostapi()
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    if spec is None:
        idx = api[f"default_{kind}_device"]
        if idx < 0:
            raise RuntimeError(f"There is no default {kind} device.")
        return idx
    devices = sd.query_devices()
    if isinstance(spec, int) or str(spec).isdigit():
        idx = int(spec)
        if not 0 <= idx < len(devices) or not devices[idx][key]:
            raise RuntimeError(f"Device {idx} cannot be used as {kind}.")
        return idx
    cands = [i for i, d in enumerate(devices) if d["hostapi"] == api_index and d[key]]
    for i in cands:
        if devices[i]["name"] == spec:
            return i
    hits = [i for i in cands if str(spec).lower() in devices[i]["name"].lower()]
    if len(hits) != 1:
        raise RuntimeError(
            f"'{spec}' matches {len(hits)} {kind} devices. "
            "See the list with:  python -m office_anc devices")
    return hits[0]


_responsive = False


def keep_responsive() -> bool:
    """Ask Windows not to slow this process down, once.

    A console program whose window is in the background can be held back for
    100 ms and more at a time, which is audible as clicks and gaps.  This
    raises the process priority and opts out of background power throttling.
    Returns whether Windows accepted it.
    """
    global _responsive
    if _responsive or sys.platform != "win32":
        return _responsive
    try:
        import ctypes
        from ctypes import wintypes

        class PowerThrottling(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                        ("StateMask", wintypes.ULONG)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                                   ctypes.c_void_p, wintypes.DWORD]
        process = kernel32.GetCurrentProcess()
        ok = bool(kernel32.SetPriorityClass(process, 0x00000080))  # HIGH_PRIORITY_CLASS
        # execution speed (1) and timer resolution (4): take control, throttling off
        for mask in (0x1 | 0x4, 0x1):
            state = PowerThrottling(1, mask, 0)
            if kernel32.SetProcessInformation(process, 4, ctypes.byref(state), ctypes.sizeof(state)):
                break
        _responsive = ok
    except Exception:  # an older Windows, or no rights: carry on as before
        _responsive = False
    return _responsive


class DuplexEngine:
    """Runs `process_d` (processing-rate samples in -> out) on the sound card."""

    def __init__(self, cfg: Config, process_d: Callable[[np.ndarray], np.ndarray]):
        self.cfg = cfg
        self.process_d = process_d
        self.dec = Decimator(cfg.fs, cfg.decim, cfg.f_lo, cfg.f_hi)
        self.itp = Interpolator(cfg.fs, cfg.decim, cfg.f_hi)
        self.in_idx = resolve_device(cfg.input_device, "input")
        self.out_idx = resolve_device(cfg.output_device, "output")
        self.out_channels = min(2, sd.query_devices(self.out_idx)["max_output_channels"])
        self.xruns = 0
        self.load = 0.0
        self.error: BaseException | None = None
        self.stream: sd.Stream | None = None
        # full-rate samples in -> out; while set it replaces `process_d`
        self.raw: Callable[[np.ndarray], np.ndarray] | None = None

    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        t0 = time.perf_counter()
        if status:
            self.xruns += 1
        try:
            if frames != self.cfg.block:
                outdata.fill(0)
                return
            x = indata[:, 0].astype(np.float64)
            raw = self.raw
            if raw is not None:
                y = raw(x)
            else:
                y = self.itp.process(self.process_d(self.dec.process(x)))
            outdata[:] = y[:, None]
        except BaseException as exc:  # never let an exception reach the audio thread
            self.error = exc
            outdata.fill(0)
            raise sd.CallbackAbort from exc
        used = (time.perf_counter() - t0) / (frames / self.cfg.fs)
        self.load += 0.05 * (used - self.load)

    def __enter__(self) -> "DuplexEngine":
        keep_responsive()
        extra = None
        if "WASAPI" in sd.query_hostapis(sd.query_devices(self.out_idx)["hostapi"])["name"]:
            extra = sd.WasapiSettings(exclusive=self.cfg.exclusive,
                                      auto_convert=not self.cfg.exclusive)
        try:
            self.stream = sd.Stream(
                samplerate=self.cfg.fs, blocksize=self.cfg.block,
                device=(self.in_idx, self.out_idx), channels=(1, self.out_channels),
                dtype="float32", latency=self.cfg.latency, callback=self._callback,
                extra_settings=extra,
            )
            self.stream.start()
        except sd.PortAudioError as exc:
            if not self.cfg.exclusive:
                raise
            raise RuntimeError(
                "The device did not open in exclusive mode. Close whatever else plays or records "
                "sound on the headset (calls, music, browser) and try again, or run with "
                f"--no-exclusive (much higher latency).\n  [{str(exc).splitlines()[0]}]"
            ) from exc
        return self

    def __exit__(self, *exc) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def check(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"Error in the audio processing: {self.error!r}")
        if self.stream is not None and not self.stream.active:
            raise RuntimeError("The audio stream stopped (was the device unplugged?).")

    def wait(self, done: Callable[[], bool], timeout: float) -> None:
        deadline = time.time() + timeout
        while not done():
            self.check()
            if time.time() > deadline:
                raise RuntimeError("The sound card did not deliver samples in time.")
            time.sleep(0.02)

    def measure_latency(self, level: float = 0.1, min_db: float = 16.0) -> tuple[float, float]:
        """Round trip of this stream in ms, and the confidence of the reading in dB.

        Plays about 2.5 s of hiss; a faint pick-up is retried, louder each time.
        """
        latency = psr = 0.0
        for attempt_level in (level, min(0.5, 2.5 * level), min(0.5, 5 * level)):
            probe = LatencyProbe(self.cfg.fs, level=attempt_level)
            self.raw = probe.process
            try:
                self.wait(lambda: probe.finished, 3 * len(probe.rec) / self.cfg.fs + 5)
            finally:
                self.raw = None
            latency, psr = probe.result()
            if psr >= min_db:
                break
        return latency, psr

    def describe(self) -> str:
        devs = sd.query_devices()
        return (f"  microphone: {devs[self.in_idx]['name']}\n"
                f"  headphones: {devs[self.out_idx]['name']}\n"
                f"  stream    : {self.cfg.fs} Hz, block {1e3 * self.cfg.block / self.cfg.fs:.1f} ms, "
                f"{'exclusive' if self.cfg.exclusive else 'shared'}")


class OutputEngine:
    """Plays what `source(frames)` returns: no microphone, large buffers.

    For sound whose timing does not matter.  With nothing to keep in step
    with, the host picks its own block size, and `cfg.latency` seconds of
    sound are queued ahead, so the computer can be busy for that long before
    the sound would break up.
    """

    def __init__(self, cfg: Config, source: Callable[[int], np.ndarray]):
        self.cfg = cfg
        self.source = source
        self.out_idx = resolve_device(cfg.output_device, "output")
        self.out_channels = min(2, sd.query_devices(self.out_idx)["max_output_channels"])
        self.xruns = 0
        self.load = 0.0
        self.worst_gap = 0.0  # longest time between two callbacks, seconds
        self.error: BaseException | None = None
        self.stream: sd.OutputStream | None = None
        self._last: float | None = None

    def _callback(self, outdata, frames, time_info, status) -> None:
        t0 = time.perf_counter()
        if status:
            self.xruns += 1
        if self._last is not None:
            self.worst_gap = max(self.worst_gap, t0 - self._last)
        self._last = t0
        try:
            outdata[:] = self.source(frames)[:, None]
        except BaseException as exc:  # never let an exception reach the audio thread
            self.error = exc
            outdata.fill(0)
            raise sd.CallbackAbort from exc
        used = (time.perf_counter() - t0) / (frames / self.cfg.fs)
        self.load += 0.05 * (used - self.load)

    def __enter__(self) -> "OutputEngine":
        keep_responsive()
        extra = None
        if "WASAPI" in sd.query_hostapis(sd.query_devices(self.out_idx)["hostapi"])["name"]:
            extra = sd.WasapiSettings(exclusive=self.cfg.exclusive,
                                      auto_convert=not self.cfg.exclusive)
        self.stream = sd.OutputStream(
            samplerate=self.cfg.fs, blocksize=0, device=self.out_idx,
            channels=self.out_channels, dtype="float32", latency=self.cfg.latency,
            callback=self._callback, extra_settings=extra)
        self.stream.start()
        return self

    def __exit__(self, *exc) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def check(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"Error in the audio processing: {self.error!r}")
        if self.stream is not None and not self.stream.active:
            raise RuntimeError("The audio stream stopped (was the device unplugged?).")

    def describe(self) -> str:
        return (f"  headphones: {sd.query_devices(self.out_idx)['name']}\n"
                f"  stream    : {self.cfg.fs} Hz, output only, "
                f"{'exclusive' if self.cfg.exclusive else 'through the Windows mixer'}")


def measure_path(cfg: Config, *, periods: int = 5, level: float = 0.2,
                 aim_seconds: float = 0.0,
                 on_start: Callable[[DuplexEngine], None] | None = None):
    """Play the test signal and fit the path from output to microphone.

    Returns (PathModel, quality 0..1, response level at the microphone in dBFS,
    number of audio drop-outs, the CalibrationSession, round trip of the stream
    in ms, confidence of that reading in dB).
    """
    session = CalibrationSession(cfg.fs_d, cfg.f_lo, cfg.f_hi, periods=periods,
                                 level=level, aim_seconds=aim_seconds)
    engine = DuplexEngine(cfg, session.process)
    with engine:
        if on_start:
            on_start(engine)
        engine.wait(lambda: session.finished,
                    aim_seconds + 2.5 * len(session.rec) / cfg.fs_d + 10)
        latency = psr = 0.0
        if session.phase == "done":  # same stream, microphone still in place
            latency, psr = engine.measure_latency()
    if session.phase == "failed":
        gain_db = 10 * np.log10(max(session.best, 1e-20) / session.base)
        trace = " ".join(f"{v:+d}" for v in session.trace)
        raise RuntimeError(
            f"The microphone did not hear the headphone steadily within {aim_seconds:.0f} s "
            f"(it needs +15 dB above the room noise for 1 s; the most was {gain_db:+.0f} dB). "
            f"Nothing was saved.\nLevel once a second (dB above the room): {trace}")
    model, quality, level_db = session.result()
    return model, quality, level_db, engine.xruns, session, latency, psr
