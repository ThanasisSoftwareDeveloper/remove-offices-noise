"""Real-time audio: microphone in, anti-noise out, through PortAudio."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import sounddevice as sd

from .config import Config
from .dsp import Decimator, Interpolator, average_periods, estimate_path, make_excitation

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
    lines = [f"Συσκευές ήχου ({api['name']}):", ""]
    for i, dev in enumerate(sd.query_devices()):
        if dev["hostapi"] != api_index:
            continue
        kind = []
        if dev["max_input_channels"]:
            kind.append("μικρόφωνο")
        if dev["max_output_channels"]:
            kind.append("έξοδος")
        marks = []
        if i == api["default_input_device"]:
            marks.append("προεπιλογή εισόδου")
        if i == api["default_output_device"]:
            marks.append("προεπιλογή εξόδου")
        mark = f"  <- {', '.join(marks)}" if marks else ""
        lines.append(f"  [{i:2d}] {dev['name']}  ({'/'.join(kind)}, "
                     f"{int(dev['default_samplerate'])} Hz){mark}")
    lines += ["", "Διάλεξε με --in / --out δίνοντας τον αριθμό ή μέρος του ονόματος."]
    return "\n".join(lines)


def resolve_device(spec: str | int | None, kind: str) -> int:
    """Device index from a number, a name fragment, or None for the default."""
    api_index, api = _hostapi()
    key = "max_input_channels" if kind == "input" else "max_output_channels"
    if spec is None:
        idx = api[f"default_{kind}_device"]
        if idx < 0:
            raise RuntimeError(f"Δεν υπάρχει προεπιλεγμένη συσκευή ({kind}).")
        return idx
    devices = sd.query_devices()
    if isinstance(spec, int) or str(spec).isdigit():
        idx = int(spec)
        if not 0 <= idx < len(devices) or not devices[idx][key]:
            raise RuntimeError(f"Η συσκευή {idx} δεν είναι κατάλληλη ({kind}).")
        return idx
    cands = [i for i, d in enumerate(devices) if d["hostapi"] == api_index and d[key]]
    for i in cands:
        if devices[i]["name"] == spec:
            return i
    hits = [i for i in cands if str(spec).lower() in devices[i]["name"].lower()]
    if len(hits) != 1:
        raise RuntimeError(
            f"Το «{spec}» ταιριάζει σε {len(hits)} συσκευές ({kind}). "
            "Δες τη λίστα με:  python -m office_anc devices")
    return hits[0]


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

    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        t0 = time.perf_counter()
        if status:
            self.xruns += 1
        try:
            if frames != self.cfg.block:
                outdata.fill(0)
                return
            y = self.itp.process(self.process_d(self.dec.process(indata[:, 0].astype(np.float64))))
            outdata[:] = y[:, None]
        except BaseException as exc:  # never let an exception reach the audio thread
            self.error = exc
            outdata.fill(0)
            raise sd.CallbackAbort from exc
        used = (time.perf_counter() - t0) / (frames / self.cfg.fs)
        self.load += 0.05 * (used - self.load)

    def __enter__(self) -> "DuplexEngine":
        extra = None
        if "WASAPI" in sd.query_hostapis(sd.query_devices(self.out_idx)["hostapi"])["name"]:
            extra = sd.WasapiSettings(exclusive=self.cfg.exclusive,
                                      auto_convert=not self.cfg.exclusive)
        self.stream = sd.Stream(
            samplerate=self.cfg.fs, blocksize=self.cfg.block,
            device=(self.in_idx, self.out_idx), channels=(1, self.out_channels),
            dtype="float32", latency=self.cfg.latency, callback=self._callback,
            extra_settings=extra,
        )
        self.stream.start()
        return self

    def __exit__(self, *exc) -> None:
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def check(self) -> None:
        if self.error is not None:
            raise RuntimeError(f"Σφάλμα στην επεξεργασία ήχου: {self.error!r}")
        if self.stream is not None and not self.stream.active:
            raise RuntimeError("Η ροή ήχου σταμάτησε (αποσυνδέθηκε η συσκευή;).")

    def describe(self) -> str:
        devs = sd.query_devices()
        lat = self.stream.latency if self.stream else (0.0, 0.0)
        return (f"  μικρόφωνο : {devs[self.in_idx]['name']}\n"
                f"  ακουστικά : {devs[self.out_idx]['name']}\n"
                f"  ροή       : {self.cfg.fs} Hz, block {1e3 * self.cfg.block / self.cfg.fs:.1f} ms, "
                f"{'exclusive' if self.cfg.exclusive else 'shared'}, δηλωμένη καθυστέρηση "
                f"{1e3 * (lat[0] + lat[1]):.0f} ms")


def measure_path(cfg: Config, *, periods: int = 5, level: float = 0.2,
                 n_period: int = 4096, on_start: Callable[[DuplexEngine], None] | None = None):
    """Play the test signal and fit the path from output to microphone.

    Returns (PathModel, quality 0..1, response level at the microphone in dBFS,
    number of audio drop-outs).
    """
    exc = make_excitation(cfg.fs_d, cfg.f_lo, cfg.f_hi, n_period, level)
    total = periods * n_period
    rec = np.zeros(total)
    state = {"pos": 0}
    fade = int(0.2 * cfg.fs_d)

    def process_d(x_d: np.ndarray) -> np.ndarray:
        i, k = state["pos"], len(x_d)
        if i >= total:
            return np.zeros(k)
        k = min(k, total - i)
        rec[i : i + k] = x_d[:k]
        idx = i + np.arange(len(x_d))
        out = exc[idx % n_period] * np.minimum(1.0, idx / fade)
        state["pos"] = i + k
        return out

    engine = DuplexEngine(cfg, process_d)
    with engine:
        if on_start:
            on_start(engine)
        deadline = time.time() + 2.5 * total / cfg.fs_d + 5
        while state["pos"] < total:
            engine.check()
            if time.time() > deadline:
                raise RuntimeError("Η κάρτα ήχου δεν έδωσε δείγματα εγκαίρως.")
            time.sleep(0.05)
    avg = average_periods(rec, n_period, skip=1)
    model, quality = estimate_path(exc, avg)
    level_db = 10 * np.log10(max(1e-20, float(np.mean(avg**2))))
    return model, quality, level_db, engine.xruns
