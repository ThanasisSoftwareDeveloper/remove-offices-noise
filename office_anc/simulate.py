"""Offline simulation: how much can be cancelled at a given latency?

No sound card is involved.  A synthetic "office" (music source, headset with
latency, leak from the ear cup into the microphone) is simulated sample by
sample, and exactly the same calibration and cancelling code as the real-time
program is run inside it.  The result is the reduction, in dB per frequency
band, of the music at the ear.
"""

from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .dsp import (
    Decimator,
    Interpolator,
    PathModel,
    PredictiveCanceller,
    average_periods,
    estimate_path,
    make_excitation,
)

BANDS = [(40, 120), (120, 250), (250, 400), (400, 4000)]


# --------------------------------------------------------------------------
# Test signals
# --------------------------------------------------------------------------


def synth_music(fs: int, seconds: float, seed: int = 0) -> np.ndarray:
    """Background-music-like signal: bass line, pad chords, kick, hi-hat, room."""
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    out = np.zeros(n)
    beat = 0.6

    def add(start: float, sig: np.ndarray) -> None:
        i = int(start * fs)
        if i < n:
            k = min(len(sig), n - i)
            out[i : i + k] += sig[:k]

    scale = np.array([55.0, 61.74, 65.41, 73.42, 82.41, 87.31, 98.0])
    t = 0.0
    while t < seconds:  # bass line
        dur = beat * rng.choice([0.5, 1.0, 1.0, 2.0])
        f = rng.choice(scale)
        tt = np.arange(int(dur * fs)) / fs
        env = np.minimum(tt / 0.01, 1.0) * np.exp(-tt / (dur * 1.5))
        env *= np.minimum((dur - tt) / 0.01, 1.0)
        tone = sum(a * np.sin(2 * np.pi * f * h * tt) for h, a in ((1, 1.0), (2, 0.5), (3, 0.25)))
        add(t, 0.5 * env * tone)
        t += dur

    t = 0.0
    while t < seconds:  # pad chords
        dur = 4 * beat
        root = rng.choice([220.0, 246.94, 261.63, 293.66, 329.63])
        tt = np.arange(int(dur * fs)) / fs
        env = np.minimum(tt / 0.3, 1.0) * np.minimum((dur - tt) / 0.3, 1.0)
        vib = 1 + 0.003 * np.sin(2 * np.pi * 5 * tt)
        chord = sum(np.sin(2 * np.pi * root * r * vib * tt) for r in (1.0, 1.26, 1.5))
        add(t, 0.12 * env * chord)
        t += dur

    tt = np.arange(int(0.3 * fs)) / fs  # kick drum
    f_inst = 45 + 75 * np.exp(-tt / 0.03)
    kick = np.sin(2 * np.pi * np.cumsum(f_inst) / fs) * np.exp(-tt / 0.08)
    for t in np.arange(0, seconds, beat):
        add(t, 0.6 * kick)

    hp = signal.butter(4, 6000, btype="highpass", fs=fs, output="sos")  # hi-hat
    tt = np.arange(int(0.08 * fs)) / fs
    for t in np.arange(beat / 2, seconds, beat / 2):
        add(t, 0.1 * signal.sosfilt(hp, rng.standard_normal(len(tt))) * np.exp(-tt / 0.02))

    tt = np.arange(int(0.5 * fs)) / fs  # room: heard from across an office
    ir = rng.standard_normal(len(tt)) * np.exp(-tt / 0.07)
    ir[: int(0.005 * fs)] = 0
    ir /= np.sqrt(np.sum(ir**2))
    out = out + 0.6 * signal.fftconvolve(out, ir)[:n]
    return out / np.max(np.abs(out)) * 0.3


def synth_speech(fs: int, seconds: float, seed: int = 0) -> np.ndarray:
    """Crude speech-like signal: jittered pitch pulses through moving formants."""
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    out = np.zeros(n)
    pos = 0
    while pos < n:
        if rng.random() < 0.25:
            pos += int(rng.uniform(0.1, 0.4) * fs)
            continue
        dur = int(rng.uniform(0.12, 0.3) * fs)
        f0a, f0b = rng.uniform(95, 180, 2)
        src = np.zeros(dur)
        p = 0.0
        while p < dur:
            src[int(p)] = 1.0
            f0 = f0a + (f0b - f0a) * p / dur
            p += fs / f0 * rng.uniform(0.97, 1.03)
        seg = np.zeros(dur)
        for fc, bw in ((rng.uniform(300, 800), 90), (rng.uniform(900, 2300), 120), (rng.uniform(2500, 3200), 160)):
            b, a = signal.iirpeak(fc, fc / bw, fs=fs)
            seg += signal.lfilter(b, a, src)
        seg *= np.hanning(dur)
        k = min(dur, n - pos)
        out[pos : pos + k] += seg[:k]
        pos += dur
    return out / np.max(np.abs(out)) * 0.3


def load_wav(path: str, fs: int) -> np.ndarray:
    rate, data = wavfile.read(path)
    x = data.astype(float)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if np.issubdtype(data.dtype, np.integer):
        x /= np.iinfo(data.dtype).max
    if rate != fs:
        g = np.gcd(int(rate), int(fs))
        x = signal.resample_poly(x, fs // g, rate // g)
    return x / max(1e-9, np.max(np.abs(x))) * 0.3


# --------------------------------------------------------------------------
# Simulated headset
# --------------------------------------------------------------------------


class SimHeadset:
    """Sound card + headphone + microphone, block by block."""

    def __init__(self, fs: int, latency_ms: float, *, leak: float = 0.15,
                 speaker_gain: float = 0.7, leak_extra_delay: int = 14):
        self.fs = fs
        self.lat = int(round(latency_ms * 1e-3 * fs))
        self.leak, self.g, self.dl = leak, speaker_gain, leak_extra_delay
        self._hp = signal.butter(2, 25, btype="highpass", fs=fs, output="sos")

    def start(self, n: int) -> None:
        self._dac = np.zeros(n + self.lat + 1)
        self._spk = np.zeros(n)
        self._zi = np.zeros((self._hp.shape[0], 2))

    def acoustic(self, pos: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Anti-noise at the ear and at the worn microphone for [pos, pos+b)."""
        seg, self._zi = signal.sosfilt(self._hp, self._dac[pos : pos + b], zi=self._zi)
        self._spk[pos : pos + b] = self.g * seg
        idx = np.arange(pos, pos + b) - self.dl
        at_mic = self.leak * np.where(idx >= 0, self._spk[np.maximum(idx, 0)], 0.0)
        return self._spk[pos : pos + b], at_mic

    def play(self, pos: int, out: np.ndarray) -> None:
        self._dac[pos + self.lat : pos + self.lat + len(out)] = out


def simulate(
    source: np.ndarray, fs: int = 48000, latency_ms: float = 20.0, *,
    decim: int = 24, block: int = 96, f_lo: float = 40.0, f_hi: float = 400.0,
    taps: int = 64, mu: float = 0.05, leak: float = 1e-3, guard_db: float = 18.0,
    warmup_s: float = 5.0, calibration_noise: float = 0.002, seed: int = 0,
) -> dict:
    """Calibrate and run on `source`.  Returns reductions per band in dB."""
    if latency_ms * 1e-3 * fs < block:
        raise ValueError("latency cannot be shorter than one audio block")
    fs_d = fs / decim
    rng = np.random.default_rng(seed)
    hs = SimHeadset(fs, latency_ms)

    def measure(position: str) -> tuple[PathModel, float]:
        n_per = 4096
        exc = make_excitation(fs_d, f_lo, f_hi, n_per)
        y_d = np.tile(exc, 4)
        dec, itp = Decimator(fs, decim, f_lo, f_hi), Interpolator(fs, decim, f_hi)
        n = len(y_d) * decim
        hs.start(n)
        rec = np.empty(len(y_d))
        for i in range(0, n, block):
            ear, mic = hs.acoustic(i, block)
            heard = (ear if position == "ear" else mic) + calibration_noise * rng.standard_normal(block)
            j = i // decim
            rec[j : j + block // decim] = dec.process(heard)
            hs.play(i, itp.process(y_d[j : j + block // decim]))
        return estimate_path(exc, average_periods(rec, n_per))

    loop, q_loop = measure("ear")
    feedback, q_fb = measure("worn")

    canc = PredictiveCanceller(loop, feedback, fs_d=fs_d, taps=taps, mu=mu, leak=leak, guard_db=guard_db)
    dec, itp = Decimator(fs, decim, f_lo, f_hi), Interpolator(fs, decim, f_hi)
    n = len(source) // block * block
    source = source[:n]
    hs.start(n)
    anti = np.empty(n)
    for i in range(0, n, block):
        ear, mic = hs.acoustic(i, block)
        anti[i : i + block] = ear
        hs.play(i, itp.process(canc.process(dec.process(source[i : i + block] + mic))))

    residual = source + anti
    w0 = int(warmup_s * fs)
    result = {
        "latency_ms": latency_ms,
        "loop_delay_ms": 1e3 * loop.delay_samples() / fs_d,
        "calibration_quality": (q_loop, q_fb),
        "trips": canc.trips,
        "bands": {},
        "total": 10 * np.log10(np.sum(residual[w0:] ** 2) / max(1e-20, np.sum(source[w0:] ** 2))),
        "residual": residual,
    }
    for lo, hi in BANDS:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
        d = signal.sosfiltfilt(sos, source)[w0:]
        e = signal.sosfiltfilt(sos, residual)[w0:]
        result["bands"][(lo, hi)] = 10 * np.log10(np.sum(e**2) / max(1e-20, np.sum(d**2)))
    return result


def report(latencies: list[float], seconds: float = 30.0, wav: str | None = None,
           fs: int = 48000) -> str:
    """Text table of reductions for music and for speech at several latencies."""
    sources = {}
    if wav:
        sources[f"WAV ({wav})"] = load_wav(wav, fs)
    else:
        t = np.arange(int(fs * seconds)) / fs
        hum = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((50, 0.1), (100, 0.06), (150, 0.03), (310, 0.02)))
        sources["Σταθερό βουητό (50 Hz + αρμονικές)"] = hum
        sources["Μουσική (συνθετική)"] = synth_music(fs, seconds)
        sources["Ομιλία (συνθετική)"] = synth_speech(fs, seconds)
    head = "  καθυστέρηση | " + " | ".join(f"{lo:>4}-{hi:<4} Hz" for lo, hi in BANDS) + " |    σύνολο"
    lines = []
    for name, src in sources.items():
        lines += ["", name, head, "  " + "-" * (len(head) - 2)]
        for lat in latencies:
            r = simulate(src, fs, lat)
            cells = " | ".join(f"{r['bands'][b]:+9.1f} dB" for b in BANDS)
            lines.append(f"  {lat:8.1f} ms | {cells} | {r['total']:+6.1f} dB")
    lines += ["", "Αρνητικό = πιο ήσυχα στο αυτί. Η μπάντα 400-4000 Hz δεν αγγίζεται σκόπιμα."]
    return "\n".join(lines)
