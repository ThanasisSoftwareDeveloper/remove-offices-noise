"""Core signal processing: band-limited predictive anti-noise.

Everything here is pure numpy/scipy and independent of the sound card, so the
same code runs in the real-time engine, in the calibration and in the offline
simulation.

Signal flow (one audio block):

    mic (fs) -> Decimator -> x_d (fs_d ~ 2 kHz, 40-400 Hz band)
             -> PredictiveCanceller -> y_d
             -> Interpolator -> headphones (fs)

Why prediction: a PC sound card needs several milliseconds to get a sample
from the microphone to the headphones, while the sound itself needs only a
fraction of a millisecond to travel from the microphone to the ear.  Simply
inverting the microphone signal would therefore arrive late and be heard as an
echo.  Instead the canceller learns, continuously, a filter that predicts what
the music will be `latency` milliseconds from now and plays the inverse of
that prediction.  Sustained bass notes and chords are predictable, speech is
much less so, which is why speech is left mostly untouched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal


# --------------------------------------------------------------------------
# Rate conversion
# --------------------------------------------------------------------------


def _lowpass(fs: float, decim: int, f_hi: float) -> np.ndarray:
    fs_d = fs / decim
    fc = min(1.6 * f_hi, 0.4 * fs_d)
    return signal.butter(6, fc, fs=fs, output="sos")


class Decimator:
    """Sound card rate -> processing rate, limited to the cancellation band."""

    def __init__(self, fs: float, decim: int, f_lo: float, f_hi: float, hi_order: int = 4):
        self.decim = int(decim)
        self._aa = _lowpass(fs, self.decim, f_hi)
        self._aa_zi = np.zeros((self._aa.shape[0], 2))
        fs_d = fs / self.decim
        self._bp = np.vstack([
            signal.butter(2, f_lo, btype="highpass", fs=fs_d, output="sos"),
            signal.butter(hi_order, f_hi, btype="lowpass", fs=fs_d, output="sos"),
        ])
        self._bp_zi = np.zeros((self._bp.shape[0], 2))

    def process(self, x: np.ndarray) -> np.ndarray:
        if len(x) % self.decim:
            raise ValueError("block length must be a multiple of the decimation")
        y, self._aa_zi = signal.sosfilt(self._aa, x, zi=self._aa_zi)
        out, self._bp_zi = signal.sosfilt(
            self._bp, y[self.decim - 1 :: self.decim], zi=self._bp_zi
        )
        return out


class Interpolator:
    """Processing rate -> sound card rate."""

    def __init__(self, fs: float, decim: int, f_hi: float):
        self.decim = int(decim)
        self._lp = _lowpass(fs, self.decim, f_hi)
        self._zi = np.zeros((self._lp.shape[0], 2))

    def process(self, y_d: np.ndarray) -> np.ndarray:
        up = np.zeros(len(y_d) * self.decim)
        up[:: self.decim] = y_d * self.decim
        out, self._zi = signal.sosfilt(self._lp, up, zi=self._zi)
        return out


# --------------------------------------------------------------------------
# Measured paths
# --------------------------------------------------------------------------


@dataclass
class PathModel:
    """Impulse response at the processing rate, stored as delay + short FIR.

    out[n] = sum_k taps[k] * in[n - offset - k]
    """

    offset: int
    taps: np.ndarray

    def delayed(self, d: float) -> "PathModel":
        """The same response `d` samples later; `d` may be fractional or negative."""
        whole = int(np.floor(d))
        frac = float(d) - whole
        taps, offset = self.taps, self.offset + whole
        if 1e-3 < frac < 1 - 1e-3:
            half = 8  # Hann-windowed sinc, accurate over the whole working band
            k = np.arange(-half, half + 1) - frac
            kern = np.sinc(k) * 0.5 * (1 + np.cos(np.pi * k / (half + 1)))
            taps, offset = np.convolve(taps, kern / kern.sum()), offset - half
        elif frac >= 1 - 1e-3:
            offset += 1
        if offset < 0:
            taps, offset = taps[-offset:], 0
        return PathModel(offset, taps)

    def delay_samples(self) -> int:
        return self.offset + int(np.argmax(np.abs(self.taps)))

    def gain(self) -> float:
        return float(np.sqrt(np.sum(self.taps**2)))

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Offline (whole-signal) filtering, used by tests and the simulation."""
        full = np.concatenate([np.zeros(self.offset), self.taps])
        return signal.lfilter(full, [1.0], x)

    def to_dict(self) -> dict:
        return {"offset": int(self.offset), "taps": [float(v) for v in self.taps]}

    @classmethod
    def from_dict(cls, d: dict) -> "PathModel":
        return cls(int(d["offset"]), np.asarray(d["taps"], dtype=float))

    @classmethod
    def pure_delay(cls, samples: int, gain: float = 1.0) -> "PathModel":
        return cls(int(samples), np.array([float(gain)]))


class _History:
    """Append-only sample history with cheap contiguous look-back views."""

    def __init__(self, lookback: int, chunk: int = 2048):
        self.n = int(lookback)
        self.chunk = int(chunk)
        self.buf = np.zeros(self.n + self.chunk)
        self.p = self.n

    def extend(self, v: np.ndarray) -> None:
        k = len(v)
        if self.p + k > len(self.buf):
            self.buf[: self.n] = self.buf[self.p - self.n : self.p]
            self.p = self.n
        self.buf[self.p : self.p + k] = v
        self.p += k

    def last(self, k: int, skip: int = 0) -> np.ndarray:
        """The k samples that end `skip` samples before the newest, oldest first."""
        end = self.p - skip
        return self.buf[end - k : end]


# --------------------------------------------------------------------------
# The canceller
# --------------------------------------------------------------------------


class PredictiveCanceller:
    """Adaptive predictor that produces the anti-noise signal.

    `loop` is the measured path from this object's output back to the
    microphone *held at the ear* (sound card latency + headphone + mic).
    The filter W is adapted so that  x[n] + (loop * W * x)[n]  is as small as
    possible, i.e. so that what the headphone will deliver cancels what the
    microphone hears.  Because x is known, the error can be computed entirely
    in software ("modified filtered-x NLMS"): no microphone inside the ear
    cup is needed while running.

    `feedback` is the same path measured with the headset worn normally.  It
    is used to subtract our own anti-noise from the microphone signal, so the
    system cannot start to howl.
    """

    MAX_TRIM = 150  # timing steps either way
    TRIM_MS = 0.1  # one timing step

    def __init__(
        self,
        loop: PathModel,
        feedback: PathModel | None = None,
        *,
        fs_d: float = 2000.0,
        taps: int = 64,
        mu: float = 0.01,
        leak: float = 1e-3,
        gain: float = 1.0,
        max_out: float = 0.5,
        noise_floor: float = 5e-5,
        guard_db: float = 18.0,
    ):
        self.fs_d = float(fs_d)
        self.L = int(taps)
        self.mu = float(mu)
        self.leak = float(leak)
        self.gain = float(gain)
        self.max_out = float(max_out)
        self.noise_floor = float(noise_floor)
        self.guard_ratio = 10 ** (guard_db / 20) if guard_db > 0 else 0.0
        self.enabled = True
        self.adapt = True

        self._base_loop = loop
        self.trim = 0
        self._set_loop(loop)

        self._fb = None
        if feedback is not None and feedback.gain() > 0:
            if feedback.offset == 0:  # y[n] is not known yet when x[n] arrives
                feedback = PathModel(1, feedback.taps[1:])
            if len(feedback.taps):
                self._fb = feedback
                self._fb_rev = feedback.taps[::-1].copy()

        reach = int(self.MAX_TRIM * self.TRIM_MS * 1e-3 * self.fs_d) + 24  # trim + fractional-delay taps
        need_x = max(self.L, loop.offset + reach + len(loop.taps))
        self._xh = _History(need_x + 2048)
        self._xfh = _History(self.L + 2048)
        need_y = (self._fb.offset + len(self._fb.taps)) if self._fb else 1
        self._yh = _History(need_y + 2048)

        self.w = np.zeros(self.L)
        self._rate_cache: dict[int, tuple] = {}
        self._eps = self.L * self.noise_floor**2

        # voice guard / watchdog state
        self._bg = 0.0  # background power
        self._p_fast = 0.0
        self._warm = 0.0
        self._hold = 0.0
        self._duck = 1.0
        self._clip_run = 0
        self._c_xs = 0.0
        self._c_ss = 0.0
        self.confidence = 0.0
        self.trips = 0
        self.guard_active = False

        # meters (smoothed powers)
        self.p_in = 0.0
        self.p_err = 0.0
        self.p_out = 0.0

    # -- configuration ------------------------------------------------------

    def _set_loop(self, loop: PathModel) -> None:
        # The predictor works on a loop scaled to unit gain and the output is
        # scaled back, so that its step size and noise floor do not depend on
        # how loud the headphone happens to be at the microphone.
        g = max(loop.gain(), 1e-12)
        # one assignment, so the audio thread never sees half an update
        self._loop_now = (loop.taps[::-1] / g, loop.offset, g)

    def set_trim(self, k: int) -> None:
        """Assume `k` timing steps (0.1 ms each) more (+) or less (-) latency."""
        k = int(np.clip(k, -self.MAX_TRIM, self.MAX_TRIM))
        self.trim = k
        self._set_loop(self._base_loop.delayed(k * self.TRIM_MS * 1e-3 * self.fs_d))

    def reset(self) -> None:
        self.w[:] = 0.0
        self._clip_run = 0
        self._c_xs = self._c_ss = 0.0

    # -- meters ---------------------------------------------------------------

    @staticmethod
    def _db(p: float) -> float:
        return 10 * np.log10(max(p, 1e-20))

    @property
    def in_db(self) -> float:
        return self._db(self.p_in)

    @property
    def out_db(self) -> float:
        return self._db(self.p_out)

    @property
    def predicted_reduction_db(self) -> float:
        """Reduction the model expects at the ear (negative = quieter)."""
        if self.p_in <= 0:
            return 0.0
        return self._db(self.p_err / self.p_in)

    # -- processing -----------------------------------------------------------

    def process(self, x_raw: np.ndarray) -> np.ndarray:
        out = np.empty(len(x_raw))
        step = 1024
        if self._fb is not None:
            step = min(step, self._fb.offset)
        for s in range(0, len(x_raw), step):
            out[s : s + step] = self._chunk(x_raw[s : s + step])
        return out

    def _rates(self, c: int) -> tuple[float, ...]:
        """Per-chunk smoothing coefficients, cached by chunk length."""
        r = self._rate_cache.get(c)
        if r is None:
            dt = c / self.fs_d
            r = (dt,) + tuple(1 - np.exp(-dt / tau) for tau in (0.03, 120.0, 1.0, 0.02, 0.5, 0.2))
            self._rate_cache[c] = r
        return r

    def _chunk(self, x_raw: np.ndarray) -> np.ndarray:
        c = len(x_raw)
        dt, a_fast, a_up, a_down, a_duck, a_meter, a_conf = self._rates(c)
        L = self.L

        # 1. remove our own anti-noise that leaked into the microphone
        if self._fb is not None:
            m, d = len(self._fb_rev), self._fb.offset
            seg = self._yh.last(m + c - 1, skip=d - c)
            x = x_raw - np.correlate(seg, self._fb_rev, mode="valid")
        else:
            x = np.asarray(x_raw, dtype=float)
        self._xh.extend(x)

        # 2. reference as it will arrive at the ear through the loop
        h_rev, d, loop_gain = self._loop_now
        m = len(h_rev)
        seg = self._xh.last(m + c - 1, skip=d)
        self._xfh.extend(np.correlate(seg, h_rev, mode="valid"))

        # 3. voice guard: a sudden, much louder signal is the wearer talking.
        #    Compare a 30 ms power envelope with a slowly rising background.
        power = float(x @ x) / c
        self._p_fast += a_fast * (power - self._p_fast)
        if self._warm < 0.5:  # start-up: just learn the background
            self._warm += dt
            self._bg += (dt / self._warm) * (power - self._bg)
        else:
            self._bg += (a_up if self._p_fast > self._bg else a_down) * (self._p_fast - self._bg)
            floor = self.noise_floor**2
            if self.guard_ratio and self._p_fast > self.guard_ratio**2 * max(self._bg, floor):
                self._hold = 0.15
            elif self._hold > 0:
                self._hold = max(0.0, self._hold - dt)
        self.guard_active = self._hold > 0
        adapting = self.adapt and not self.guard_active

        # 4. adapt and produce the output, sample by sample
        w, mu, eps = self.w, self.mu, self._eps
        xf_buf, x_buf = self._xfh.buf, self._xh.buf
        fa = self._xfh.p - c - L + 1  # start of the window for the first sample
        xa = self._xh.p - c - L + 1
        y = np.empty(c)
        s_virtual = np.empty(c)  # anti-noise as the model says it reaches the ear
        keep = 1.0 - mu * self.leak
        for j in range(c):
            xfv = xf_buf[fa + j : fa + j + L]
            s_j = w @ xfv
            s_virtual[j] = s_j
            if adapting:
                w *= keep
                w -= (mu * (x[j] + s_j) / (xfv @ xfv + eps)) * xfv
            y[j] = w @ x_buf[xa + j : xa + j + L]
        y /= loop_gain

        # 5. confidence: scale the anti-noise by how well it has matched the
        #    noise lately (1 = perfectly, 0 = not at all).  For unpredictable
        #    sound such as speech this fades the output out instead of adding
        #    garbage; for steady sound it stays at 1.
        p_xx = float(x @ x) / c
        p_xs = float(x @ s_virtual) / c
        p_ss = float(s_virtual @ s_virtual) / c
        self._c_xs += a_conf * (p_xs - self._c_xs)
        self._c_ss += a_conf * (p_ss - self._c_ss)
        conf = min(1.0, max(0.0, -self._c_xs / (self._c_ss + 1e-20)))
        self.confidence = conf

        # output gain, with a short fade when muting / un-muting
        target = 0.0 if (self.guard_active or not self.enabled) else 1.0
        if self._duck == target:
            y *= self.gain * conf * target
        else:
            duck0 = self._duck
            self._duck += a_duck * (target - self._duck)
            if abs(self._duck - target) < 1e-3:
                self._duck = target
            y *= self.gain * conf * np.linspace(duck0, self._duck, c, endpoint=False)

        # 6. safety: hard ceiling, and a watchdog that restarts a runaway filter
        peak = float(np.max(np.abs(y)))
        if peak > self.max_out:
            np.clip(y, -self.max_out, self.max_out, out=y)
            self._clip_run += c
        else:
            self._clip_run = max(0.0, self._clip_run - 0.25 * c)
        if self._clip_run > 0.2 * self.fs_d or not np.isfinite(peak):
            self.reset()
            self.trips += 1
            y[:] = 0.0
        self._yh.extend(y)

        # 7. meters
        self.p_in += a_meter * (p_xx - self.p_in)
        self.p_err += a_meter * (p_xx + 2 * conf * p_xs + conf * conf * p_ss - self.p_err)
        self.p_out += a_meter * (float(y @ y) / c - self.p_out)
        return y


# --------------------------------------------------------------------------
# Calibration maths
# --------------------------------------------------------------------------


def make_excitation(
    fs_d: float, f_lo: float, f_hi: float, n_period: int = 4096,
    level: float = 0.2, seed: int = 1,
) -> np.ndarray:
    """One period of a flat-spectrum, random-phase test signal in the band."""
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(n_period, 1 / fs_d)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    spec = np.zeros(len(freqs), dtype=complex)
    spec[band] = np.exp(2j * np.pi * rng.random(int(band.sum())))
    x = np.fft.irfft(spec, n_period)
    return x * (level / np.max(np.abs(x)))


def estimate_path(
    exc: np.ndarray, rec: np.ndarray, *, pre: int = 8, post: int = 100,
    ridge: float = 1e-3,
) -> tuple[PathModel, float]:
    """Fit a PathModel to one steady-state period of excitation/response.

    Returns the model and its quality: the fraction (0..1) of the recorded
    energy that the model explains.  Low quality means the test signal was
    too quiet compared with the room, or the wrong devices are selected.
    """
    n = len(exc)
    E, R = np.fft.rfft(exc), np.fft.rfft(rec)
    xcorr = np.fft.irfft(R * np.conj(E), n)
    acorr = np.fft.irfft(np.abs(E) ** 2, n)
    peak = int(np.argmax(np.abs(signal.hilbert(xcorr))[: n // 2]))
    offset = max(0, peak - pre)
    m = pre + post
    idx = np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
    A = acorr[idx] + ridge * acorr[0] * np.eye(m)
    taps = np.linalg.solve(A, xcorr[offset : offset + m])

    full = np.zeros(n)
    full[offset : offset + m] = taps
    pred = np.fft.irfft(np.fft.rfft(full) * E, n)
    total = float(rec @ rec)
    quality = 0.0 if total <= 0 else max(0.0, 1.0 - float(np.sum((rec - pred) ** 2)) / total)
    return PathModel(offset, taps), quality


def average_periods(rec: np.ndarray, n_period: int, skip: int = 1) -> np.ndarray:
    """Average the steady-state periods of a recording of a periodic signal."""
    k = len(rec) // n_period
    if k <= skip:
        raise ValueError("recording too short")
    return rec[skip * n_period : k * n_period].reshape(k - skip, n_period).mean(axis=0)


class CalibrationSession:
    """Plays the test signal, optionally waits for a good microphone position,
    then records the response.  Pure sample-in / sample-out, no sound card.

    With `aim_seconds` > 0 the session first listens to the room for a second,
    then plays the test signal continuously until the microphone hears it
    clearly and steadily (the microphone has been brought to the ear cup).  It
    signals this with a short silence and only then starts measuring, so the
    person holding the headset gets feedback through the sound itself.
    """

    def __init__(self, fs_d: float, f_lo: float, f_hi: float, *, periods: int = 5,
                 level: float = 0.2, n_period: int = 4096, aim_seconds: float = 0.0,
                 aim_db: float = 15.0):
        self.fs_d = fs_d
        self.exc = make_excitation(fs_d, f_lo, f_hi, n_period, level)
        self.n_period = n_period
        self.rec = np.zeros(periods * n_period)
        self.aim_samples = int(aim_seconds * fs_d)
        self.aim_ratio = 10 ** (aim_db / 10)
        self.phase = "baseline" if aim_seconds > 0 else "measure"
        self.base = 0.0  # in-band room power before the test signal
        self.best = 0.0  # strongest pick-up seen while aiming
        self.trace: list[int] = []  # pick-up in dB above the room, once a second
        self._t = 0  # samples spent in the current phase
        self._p = 0.0
        self._run = 0
        self._run_min = self._run_max = 0.0
        self._fade = int(0.2 * fs_d)

    @property
    def finished(self) -> bool:
        return self.phase in ("done", "failed")

    def _enter(self, phase: str) -> None:
        self.phase, self._t = phase, 0

    def _play(self, k: int) -> np.ndarray:
        idx = self._t + np.arange(k)
        return self.exc[idx % self.n_period] * np.minimum(1.0, idx / self._fade)

    def process(self, x_d: np.ndarray) -> np.ndarray:
        k = len(x_d)
        out = np.zeros(k)
        power = float(x_d @ x_d) / max(1, k)
        if self.phase == "baseline":
            if self._t >= 0.3 * self.fs_d:  # skip the filters' start-up
                self.base += power * k
            self._t += k
            if self._t >= 1.3 * self.fs_d:
                self.base = max(self.base / (self._t - 0.3 * self.fs_d), 1e-12)
                self._enter("aim")
        elif self.phase == "aim":
            out = self._play(k)
            self._p += (1 - np.exp(-k / (0.3 * self.fs_d))) * (power - self._p)
            self._t += k
            if self._t > 0.6 * self.fs_d:
                self.best = max(self.best, self._p)
            if self._t >= (len(self.trace) + 1) * self.fs_d:  # once a second
                self.trace.append(round(10 * np.log10(max(self._p, 1e-20) / self.base)))
            if self._p > self.aim_ratio * self.base:
                if self._run == 0:
                    self._run_min = self._run_max = self._p
                self._run += k
                self._run_min = min(self._run_min, self._p)
                self._run_max = max(self._run_max, self._p)
                if self._run_max > 10 * self._run_min:  # handling noise, not a steady signal
                    self._run = 0
            else:
                self._run = 0
            if self._run >= 1.0 * self.fs_d:
                self._enter("pause")
            elif self._t >= self.aim_samples:
                self._enter("failed")
        elif self.phase == "pause":
            self._t += k
            if self._t >= 0.7 * self.fs_d:
                self._enter("measure")
        elif self.phase == "measure":
            n = min(k, len(self.rec) - self._t)
            self.rec[self._t : self._t + n] = x_d[:n]
            out = self._play(k)
            self._t += n
            if self._t >= len(self.rec):
                self._enter("done")
        return out

    def result(self) -> tuple[PathModel, float, float]:
        """(model, quality 0..1, response level at the microphone in dBFS)."""
        avg = average_periods(self.rec, self.n_period, skip=1)
        model, quality = estimate_path(self.exc, avg)
        return model, quality, 10 * np.log10(max(1e-20, float(np.mean(avg**2))))


# --------------------------------------------------------------------------
# Stream latency probe
# --------------------------------------------------------------------------


def make_probe(fs: float, n_period: int, f_lo: float = 700.0, f_hi: float = 7000.0,
               seed: int = 3) -> np.ndarray:
    """One period of a wideband hiss with peak 1, for timing measurements."""
    rng = np.random.default_rng(seed)
    freqs = np.fft.rfftfreq(n_period, 1 / fs)
    band = (freqs >= f_lo) & (freqs <= min(f_hi, 0.45 * fs))
    spec = np.zeros(len(freqs), dtype=complex)
    spec[band] = np.exp(2j * np.pi * rng.random(int(band.sum())))
    x = np.fft.irfft(spec, n_period)
    return x / np.max(np.abs(x))


def probe_delay(exc: np.ndarray, avg: np.ndarray, fs: float) -> tuple[float, float]:
    """Delay of `avg` (one averaged period) behind `exc`, and how sure it is.

    Returns (delay in samples, peak-to-background ratio in dB).  The first
    strong arrival wins over a later, slightly stronger reflection.
    """
    n = len(exc)
    xc = np.fft.irfft(np.fft.rfft(avg) * np.conj(np.fft.rfft(exc)), n)
    env = np.abs(signal.hilbert(xc))
    top = int(np.argmax(env))
    back = np.arange(top - int(5e-3 * fs), top + 1) % n
    strong = back[(env[back] >= 0.5 * env[top])
                  & (env[back] >= env[(back - 1) % n]) & (env[back] >= env[(back + 1) % n])]
    pk = int(strong[0]) if len(strong) else top
    a, b, c = env[(pk - 1) % n], env[pk], env[(pk + 1) % n]
    denom = a - 2 * b + c
    frac = 0.5 * (a - c) / denom if denom < 0 else 0.0
    keep = np.ones(n, dtype=bool)
    keep[(top + np.arange(-int(8e-3 * fs), int(8e-3 * fs) + 1)) % n] = False
    background = float(np.sqrt(np.mean(env[keep] ** 2))) + 1e-30
    return pk + float(frac), 20 * np.log10(max(env[top], 1e-30) / background)


class LatencyProbe:
    """Measures the round trip of the sound card stream it is run on.

    Works at the full sample rate, sample-in / sample-out like the other
    sessions.  The hiss it plays is found again in the microphone signal by
    correlation, which works even when the microphone hears the headphone only
    faintly - so the headset can be worn normally while it runs.
    """

    def __init__(self, fs: float, *, periods: int = 4, level: float = 0.1,
                 period_seconds: float = 0.5):
        self.fs = float(fs)
        self.n_period = int(period_seconds * fs)
        self.exc = make_probe(fs, self.n_period)
        self.level = float(level)
        self.rec = np.zeros((periods + 1) * self.n_period)  # first period is run-in
        self._t = 0
        self._fade = int(0.02 * fs)

    @property
    def finished(self) -> bool:
        return self._t >= len(self.rec)

    def process(self, x: np.ndarray) -> np.ndarray:
        k = len(x)
        left = len(self.rec) - self._t
        if left <= 0:
            return np.zeros(k)
        n = min(k, left)
        idx = self._t + np.arange(n)
        self.rec[idx] = x[:n]
        out = np.zeros(k)
        ramp = np.minimum(1.0, np.minimum(idx, len(self.rec) - 1 - idx) / self._fade)
        out[:n] = self.level * ramp * self.exc[idx % self.n_period]
        self._t += n
        return out

    def result(self) -> tuple[float, float]:
        """(round-trip latency in milliseconds, confidence in dB)."""
        avg = average_periods(self.rec, self.n_period, skip=1)
        delay, psr = probe_delay(self.exc, avg, self.fs)
        return 1e3 * delay / self.fs, psr


# --------------------------------------------------------------------------
# Masking
# --------------------------------------------------------------------------


class Masker:
    """Covers the room's sound with a steady noise of the same colour.

    Where cancelling cannot reach (everything above a few hundred Hz), the
    music can still be made inaudible by hiding it.  The masker first listens
    to the room in silence for `learn` seconds and keeps what it heard as its
    reference: the room's spectrum in half-octave bands and its loudness.  It
    then plays a noise with that spectrum, `level_db` louder than the room
    was at the microphone, and holds it steady.

    It deliberately does not keep listening while it plays: a headset
    microphone hears the headphones too, so a masker that follows the
    microphone ends up following itself, drifting louder and changing colour.
    `relearn()` fades the noise out and measures the room again.

    `follow=True` is the adaptive variant for low levels only (at most
    FOLLOW_MAX_DB): it tracks the room's loudness, up within a second and
    down over `release` seconds, ignoring the wearer's voice.

    Full sample rate, sample-in / sample-out like the other sessions.
    """

    MAX_LEVEL_DB = 50.0
    FOLLOW_MAX_DB = 30.0  # above this the microphone hears the headphones

    def __init__(self, fs: float, *, level_db: float = 26.0, tilt_db: float = -3.0,
                 f_lo: float = 125.0, f_hi: float = 8000.0, n_fft: int = 2048,
                 ceiling_db: float = -20.0, learn: float = 8.0, reference=None,
                 follow: bool = False, guard_db: float = 15.0, release: float = 60.0,
                 seed: int = 0):
        self.fs = float(fs)
        self.n = int(n_fft)
        self.hop = self.n // 2
        self.level_db = float(level_db)  # noise out re. the room at the microphone
        self.tilt_db = float(tilt_db)  # dB per octave: negative = darker noise
        self.ceiling = 10 ** (ceiling_db / 10)  # highest output power
        self.learn = max(float(learn), 0.5)
        self.follow = bool(follow)
        self.guard = 10 ** (guard_db / 10) if guard_db > 0 else 0.0
        self.enabled = True
        self.voice = False

        freqs = np.fft.rfftfreq(self.n, 1 / self.fs)
        f_hi = min(f_hi, 0.45 * self.fs)
        n_bands = max(1, int(round(2 * np.log2(f_hi / f_lo))))
        edges = f_lo * (f_hi / f_lo) ** (np.arange(n_bands + 1) / n_bands)
        band = np.searchsorted(edges, freqs, side="right") - 1
        self._used = (freqs >= edges[0]) & (freqs < edges[-1])
        self._band = band[self._used]
        self._bins = np.maximum(np.bincount(self._band, minlength=n_bands), 1)
        self._log_f = np.log(freqs[self._used])
        self._log_c = np.log(np.sqrt(edges[:-1] * edges[1:]))
        self._octaves = (self._log_c - np.log(1000.0)) / np.log(2.0)
        self._win_in = np.hanning(self.n + 1)[:-1]
        self._norm_in = 2.0 / (self.n * float(np.sum(self._win_in**2)))
        self._win_out = np.sin(np.pi * (np.arange(self.n) + 0.5) / self.n)

        dt = self.hop / self.fs
        self._dt = dt
        self._a_shape, self._a_up, self._a_down, self._a_fade = (
            1 - np.exp(-dt / tau) for tau in (8.0, 0.7, max(release, 0.1), 0.25))

        self.shape = None  # power of the room per band (the reference, or tracked)
        self.env = 0.0  # total power of the room (the reference, or tracked)
        self.mic_power = 0.0  # what the microphone hears right now, for the meter
        self.out_power = 0.0
        self.learning = True
        self.new_reference = False  # set when a measurement finishes; the caller may clear it
        self._frames: list = []
        self._learn_left = self.learn
        self._settle = 0.0
        self._hold = 0.0
        self._held_for = 0.0
        self._fade = 0.0
        self._rng = np.random.default_rng(seed)
        self._x = np.zeros(0)
        self._fifo = np.zeros(0)
        self._tail = np.zeros(self.hop)

        if reference is not None:
            shape, room_db = reference
            shape = np.asarray(shape, dtype=float)
            if shape.shape == (n_bands,) and np.all(shape >= 0) and shape.sum() > 0:
                self.shape = shape * (10 ** (room_db / 10) / shape.sum())
                self.env = float(self.shape.sum())
                self.learning = False

    # -- meters and reference -------------------------------------------------

    @property
    def room_db(self) -> float:
        return 10 * np.log10(max(self.env, 1e-20))

    @property
    def mic_db(self) -> float:
        return 10 * np.log10(max(self.mic_power, 1e-20))

    @property
    def out_db(self) -> float:
        return 10 * np.log10(max(self.out_power, 1e-20))

    @property
    def max_level_db(self) -> float:
        return self.FOLLOW_MAX_DB if self.follow else self.MAX_LEVEL_DB

    @property
    def reference(self):
        """(relative power per band, room level in dB), to store and reuse."""
        if self.shape is None:
            return None
        total = float(self.shape.sum())
        return [float(v) for v in self.shape / total], float(10 * np.log10(total))

    def relearn(self) -> None:
        """Fade the noise out, listen to the room again, fade back in."""
        self._frames = []
        self._learn_left = self.learn
        self._settle = 1.5  # the fade-out and the sound card's delay
        self.learning = True

    # -- analysis ---------------------------------------------------------------

    def _analyse(self, frame: np.ndarray) -> None:
        spec = np.fft.rfft(frame * self._win_in)[self._used]
        p = self._norm_in * np.bincount(self._band, weights=spec.real**2 + spec.imag**2,
                                        minlength=len(self._bins))
        total = float(p.sum())
        dt = self._dt
        self.mic_power += 0.2 * (total - self.mic_power)
        if self.learning:
            if self._settle > 0:
                self._settle -= dt
                return
            self._frames.append(p)
            self._learn_left -= dt
            if self._learn_left <= 0:
                # the median over time: a cough, a word or a key click during
                # the measurement does not end up in the reference
                self.shape = np.maximum(np.median(np.array(self._frames), axis=0), 1e-20)
                self.env = float(self.shape.sum())
                self._frames = []
                self._hold = self._held_for = 0.0
                self.learning = False
                self.new_reference = True
            return
        if not self.follow:
            return
        # The wearer's own voice is far louder at the microphone than the room:
        # do not let it pull the noise up.  If the "voice" never ends it was
        # the room getting louder after all.
        if self.guard and total > self.guard * max(self.env, 1e-14):
            self._hold = 0.5
            self._held_for += dt
            if self._held_for > 5.0:
                self._hold = self._held_for = 0.0
        elif self._hold > 0:
            self._hold = max(0.0, self._hold - dt)
        else:
            self._held_for = 0.0
        self.voice = self._hold > 0
        if not self.voice:
            self.shape = self.shape + self._a_shape * (p - self.shape)
            # follow the loudness in dB, so that a big drop is followed as
            # quickly as a small one
            step = np.log(max(total, 1e-20) / max(self.env, 1e-20))
            self.env *= float(np.exp((self._a_up if step > 0 else self._a_down) * step))

    # -- synthesis --------------------------------------------------------------

    def _synth(self) -> np.ndarray:
        """The next `hop` samples of noise."""
        shape = self.shape
        playing = self.enabled and not self.learning and shape is not None
        self._fade += self._a_fade * ((1.0 if playing else 0.0) - self._fade)
        if shape is None or self._fade < 1e-4:
            self.out_power = 0.0
            out, self._tail = self._tail, np.zeros(self.hop)
            return out
        target = self.env * 10 ** (min(self.level_db, self.max_level_db) / 10)
        target = min(target, self.ceiling)
        self.out_power = target * self._fade**2
        density = shape / self._bins * 10 ** (self.tilt_db * self._octaves / 10)
        per_bin = np.exp(np.interp(self._log_f, self._log_c, np.log(np.maximum(density, 1e-30))))
        per_bin *= target / float(per_bin.sum())  # the tilt changes the colour, not the level
        spec = np.zeros(self.n // 2 + 1, dtype=complex)
        phase = 2 * np.pi * self._rng.random(len(per_bin))
        spec[self._used] = np.sqrt(per_bin * self.n**2 / 2) * np.exp(1j * phase)
        frame = np.fft.irfft(spec, self.n) * self._win_out * self._fade
        out = self._tail + frame[: self.hop]
        self._tail = frame[self.hop :]
        return out

    def render(self, k: int) -> np.ndarray:
        """The next `k` samples of noise, without listening to anything."""
        while len(self._fifo) < k:
            self._fifo = np.concatenate([self._fifo, self._synth()])
        y, self._fifo = self._fifo[:k], self._fifo[k:]
        return np.clip(y, -0.9, 0.9)

    def process(self, x: np.ndarray) -> np.ndarray:
        """Listen to `x` from the microphone and return as many samples of noise."""
        self._x = np.concatenate([self._x, x])
        while len(self._x) >= self.n:
            self._analyse(self._x[: self.n])
            self._x = self._x[self.hop :]
        return self.render(len(x))
