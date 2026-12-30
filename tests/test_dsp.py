import numpy as np

from office_anc.config import Config
from office_anc.dsp import (
    CalibrationSession,
    Decimator,
    Interpolator,
    LatencyProbe,
    Masker,
    PathModel,
    PredictiveCanceller,
    average_periods,
    estimate_path,
    make_excitation,
)
from office_anc.simulate import simulate, synth_speech

FS, DECIM, FS_D = 48000, 24, 2000.0


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def tone(freqs, seconds, fs=FS_D, amp=0.05):
    t = np.arange(int(seconds * fs)) / fs
    return sum(amp * np.sin(2 * np.pi * f * t + i) for i, f in enumerate(freqs))


def test_rate_conversion_keeps_in_band_level():
    x = tone([150], 1.0, fs=FS, amp=0.1)
    y = Interpolator(FS, DECIM, 400).process(Decimator(FS, DECIM, 40, 400).process(x))
    assert abs(20 * np.log10(rms(y[FS // 2:]) / rms(x[FS // 2:]))) < 1.0


def test_rate_conversion_rejects_out_of_band():
    x = tone([3000], 1.0, fs=FS, amp=0.1)
    y = Decimator(FS, DECIM, 40, 400).process(x)
    assert rms(y[len(y) // 2:]) < 1e-4


def test_estimate_path_finds_delay_and_gain():
    true = PathModel(30, np.array([0.5, 0.2, -0.1]))
    exc = make_excitation(FS_D, 40, 400)
    rec = true.apply(np.tile(exc, 4))
    rec += 0.002 * np.random.default_rng(0).standard_normal(len(rec))
    model, quality = estimate_path(exc, average_periods(rec, len(exc)))
    assert quality > 0.95
    assert abs(model.delay_samples() - 30) <= 1
    probe = tone([90, 210], 2.0)
    assert rms(model.apply(probe) - true.apply(probe)) < 0.05 * rms(true.apply(probe))


def test_canceller_removes_predictable_tones_despite_latency():
    loop = PathModel(40, np.array([0.8]))  # 20 ms of latency
    canc = PredictiveCanceller(loop, fs_d=FS_D, guard_db=0)
    x = tone([70, 110, 240], 12.0)
    y = np.concatenate([canc.process(x[i:i + 8]) for i in range(0, len(x), 8)])
    residual = x + loop.apply(y)
    tail = slice(-int(2 * FS_D), None)
    assert 20 * np.log10(rms(residual[tail]) / rms(x[tail])) < -25
    assert canc.predicted_reduction_db < -25


def test_feedback_path_is_neutralised():
    loop = PathModel(40, np.array([0.8]))
    leak = PathModel(42, np.array([0.3]))
    canc = PredictiveCanceller(loop, leak, fs_d=FS_D, guard_db=0)
    x = tone([70, 110], 12.0)
    y_hist = np.zeros(len(x) + 8)
    out = np.zeros(len(x))
    for i in range(0, len(x), 8):  # the microphone also hears our own output
        mic = x[i:i + 8] + 0.3 * y_hist[i - 42:i - 34] if i >= 48 else x[i:i + 8]
        out[i:i + 8] = y_hist[i:i + 8] = canc.process(mic)
    residual = x + loop.apply(out)
    tail = slice(-int(2 * FS_D), None)
    assert canc.trips == 0
    assert 20 * np.log10(rms(residual[tail]) / rms(x[tail])) < -20


def test_output_never_exceeds_ceiling():
    canc = PredictiveCanceller(PathModel(10, np.array([0.01])), fs_d=FS_D, max_out=0.25, guard_db=0)
    x = tone([100], 5.0, amp=0.9)
    y = canc.process(x)
    assert np.max(np.abs(y)) <= 0.25 + 1e-12
    assert np.isfinite(y).all()


def test_voice_guard_freezes_and_mutes_on_sudden_loud_input():
    canc = PredictiveCanceller(PathModel(20, np.array([1.0])), fs_d=FS_D, guard_db=18)
    quiet = tone([100], 6.0, amp=0.01)
    for i in range(0, len(quiet), 8):
        canc.process(quiet[i:i + 8])
    assert not canc.guard_active
    w_before = canc.w.copy()
    loud = tone([140], 0.3, amp=0.5)
    y = np.concatenate([canc.process(loud[i:i + 8]) for i in range(0, len(loud), 8)])
    assert canc.guard_active
    assert np.array_equal(canc.w, w_before)
    assert rms(y[-100:]) < 1e-3


def test_disable_mutes_output():
    canc = PredictiveCanceller(PathModel(20, np.array([1.0])), fs_d=FS_D, guard_db=0)
    x = tone([100], 4.0)
    canc.process(x[:4000])
    canc.enabled = False
    y = np.concatenate([canc.process(x[i:i + 8]) for i in range(4000, 8000, 8)])
    assert rms(y[-200:]) == 0.0


def test_simulation_cancels_hum_and_leaves_speech_alone():
    t = np.arange(FS * 8) / FS
    hum = 0.1 * np.sin(2 * np.pi * 50 * t) + 0.05 * np.sin(2 * np.pi * 150 * t)
    r = simulate(hum, FS, latency_ms=20, warmup_s=4)
    assert min(r["calibration_quality"]) > 0.9
    assert r["bands"][(40, 120)] < -20 and r["bands"][(120, 250)] < -20
    r = simulate(synth_speech(FS, 8), FS, latency_ms=20, warmup_s=2)
    assert abs(r["total"]) < 0.5


def test_config_roundtrip(tmp_path):
    cfg = Config(input_device="Mikrofon äöü", gain=0.8, trim=-2,
                 loop=PathModel(12, np.array([0.5, 0.1])).to_dict())
    path = tmp_path / "c.json"
    cfg.save(path)
    back = Config.load(path)
    assert back == cfg
    assert back.loop_model().offset == 12
    assert Config.load(tmp_path / "missing.json") == Config()


def _run_session(session, gain_at, seconds, delay=30, noise=1e-3):
    """Feed the session its own output through a delayed path whose gain changes over time."""
    rng = np.random.default_rng(0)
    played = np.zeros(int(seconds * FS_D) + 8)
    for i in range(0, int(seconds * FS_D), 8):
        heard = gain_at(i / FS_D) * played[i - delay:i - delay + 8] if i >= delay else np.zeros(8)
        played[i:i + 8] = session.process(heard + noise * rng.standard_normal(8))
        if session.finished:
            break
    return i / FS_D


def test_calibration_waits_until_microphone_is_in_place():
    session = CalibrationSession(FS_D, 40, 400, aim_seconds=30)
    t_end = _run_session(session, lambda t: 0.001 if t < 6 else 0.5, seconds=40)
    assert session.phase == "done"
    assert t_end > 6 + 1.0 + 0.7 + 5 * 4096 / FS_D - 0.5  # did not start before the move
    assert max(session.trace[:4]) < 15 <= session.trace[-1]  # aiming starts 1.3 s in
    model, quality, _ = session.result()
    assert quality > 0.9
    assert abs(model.delay_samples() - 30) <= 1


def test_calibration_gives_up_if_microphone_never_hears_the_headphone():
    session = CalibrationSession(FS_D, 40, 400, aim_seconds=5)
    _run_session(session, lambda t: 0.001, seconds=20)
    assert session.phase == "failed"
    assert session.best < 15 * session.base
    assert len(session.trace) == 5


def test_path_model_can_be_moved_by_a_fraction_of_a_sample():
    model = PathModel(10, np.array([0.2, 1.0, -0.4, 0.1]))
    t = np.arange(4000) / FS_D
    for d in (0.3, 2.6, -1.25, 3.0):
        for f in (40, 150, 400):
            want = model.apply(np.sin(2 * np.pi * f * (t - d / FS_D)))
            got = model.delayed(d).apply(np.sin(2 * np.pi * f * t))
            assert np.max(np.abs(want[500:] - got[500:])) < 0.01


def _run_probe(latency_ms, gain, noise, block=192):
    probe = LatencyProbe(FS)
    delay = latency_ms * 1e-3 * FS
    played = np.zeros(len(probe.rec) + block)
    rng = np.random.default_rng(0)
    n = 0
    while not probe.finished:
        pos = n + np.arange(block) - delay
        i0 = np.floor(pos).astype(int)
        frac = pos - i0
        a = np.where(i0 >= 0, played[np.maximum(i0, 0)], 0.0)
        b = np.where(i0 + 1 >= 0, played[np.maximum(i0 + 1, 0)], 0.0)
        mic = gain * ((1 - frac) * a + frac * b) + noise * rng.standard_normal(block)
        played[n : n + block] = probe.process(mic)
        n += block
    return probe.result()


def test_latency_probe_finds_the_round_trip_even_from_a_faint_pick_up():
    for latency_ms in (17.77, 20.3, 122.4):
        got, confidence = _run_probe(latency_ms, gain=0.005, noise=0.0005)
        assert abs(got - latency_ms) < 0.05
        assert confidence > 16


def test_latency_probe_reports_low_confidence_when_nothing_is_heard():
    _, confidence = _run_probe(20.0, gain=0.0, noise=0.001)
    assert confidence < 16


def test_quiet_headphone_and_quiet_room_still_cancel():
    # As measured on a real headset: the room at about -70 dBFS at the
    # microphone and a loop gain of 0.015.  The predictor must not depend on
    # either being close to 1.
    delay, gain = 43, 0.015
    x = tone([150, 290], 12.0, amp=3e-4)
    canc = PredictiveCanceller(PathModel.pure_delay(delay, gain), fs_d=FS_D, guard_db=0, max_out=1.0)
    y = np.concatenate([canc.process(x[i : i + 4]) for i in range(0, len(x), 4)])
    ear = x.copy()
    ear[delay:] += gain * y[:-delay]
    tail = slice(int(8 * FS_D), None)
    assert rms(ear[tail]) < 0.1 * rms(x[tail])


def _room(seconds, level=1e-3, seed=5):
    """Band-limited 'music' at the microphone: energy between 300 and 1200 Hz."""
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / FS)
    spec[(f < 300) | (f > 1200)] = 0
    x = np.fft.irfft(spec, n)
    return x * (level / rms(x))


def _mask(masker, x, block=480):
    return np.concatenate([masker.process(x[i : i + block]) for i in range(0, len(x) - block + 1, block)])


def _band_rms(x, lo, hi):
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / FS)
    spec[(f < lo) | (f > hi)] = 0
    return rms(np.fft.irfft(spec, len(x)))


def _db(x):
    return 20 * np.log10(rms(x) + 1e-20)


def test_masker_learns_the_room_then_plays_its_colour_at_the_set_level():
    x = _room(12.0)
    masker = Masker(FS, level_db=20.0, tilt_db=0.0, learn=4.0)
    y = _mask(masker, x)
    assert rms(y[: 3 * FS]) == 0.0  # silent while it listens
    assert masker.new_reference and not masker.learning
    tail = slice(7 * FS, len(y))
    assert abs(_db(y[tail]) - _db(x[tail]) - 20.0) < 2.0
    # the noise sits where the room's sound is, not everywhere
    assert _band_rms(y[tail], 300, 1200) > 3 * _band_rms(y[tail], 2500, 8000)

    # a stored reference is used straight away, with no listening first,
    # and the noise can be made without a microphone at all
    alone = Masker(FS, level_db=20.0, tilt_db=0.0, reference=masker.reference)
    y3 = np.concatenate([alone.render(k) for k in (480, 1024, 7, 4800, 48000, 96000)])
    assert abs(_db(y3[FS:]) - _db(x) - 20.0) < 2.0
    again = Masker(FS, level_db=20.0, tilt_db=0.0, reference=masker.reference)
    y2 = _mask(again, _room(4.0, 1e-5))
    assert abs(_db(y2[2 * FS :]) - _db(x) - 20.0) < 2.0


def test_masker_stays_steady_whatever_the_microphone_hears():
    """A headset microphone hears the headphones.  The noise must not follow it."""
    masker = Masker(FS, level_db=40.0, ceiling_db=-6.0, learn=3.0)
    room, block = _room(16.0), 480
    leak = 10 ** (-28 / 20)  # headphone to microphone, as measured on a real headset
    y_prev, out = np.zeros(block), []
    for i in range(0, len(room) - block + 1, block):
        y_prev = masker.process(room[i : i + block] + leak * y_prev)
        out.append(y_prev)
    y = np.concatenate(out)
    early, late = _db(y[5 * FS : 7 * FS]), _db(y[14 * FS : 16 * FS])
    assert abs(early - (_db(room) + 40.0)) < 2.0
    assert abs(late - early) < 0.5

    # ... and a quieter or louder room does not move it either
    x = np.concatenate([_room(8.0, 1e-3), _room(6.0, 1e-4, seed=6), _room(6.0, 1e-2, seed=7)])
    y = _mask(Masker(FS, level_db=20.0, learn=3.0), x)
    levels = [_db(y[a * FS : b * FS]) for a, b in ((5, 8), (11, 14), (17, 20))]
    assert max(levels) - min(levels) < 0.5


def test_masker_measures_again_on_request_and_respects_its_ceiling():
    masker = Masker(FS, level_db=20.0, learn=3.0)
    y1 = _mask(masker, _room(8.0, 1e-3))
    masker.relearn()
    y2 = _mask(masker, _room(10.0, 4e-3, seed=6))
    assert rms(y2[int(2.5 * FS) : 4 * FS]) < 1e-5  # quiet while it listens again
    assert abs(_db(y2[8 * FS :]) - _db(y1[5 * FS :]) - 12.0) < 2.0

    y = _mask(Masker(FS, level_db=40.0, ceiling_db=-30.0, learn=2.0), _room(8.0, 1e-2))
    assert _db(y[5 * FS :]) < -29.0


def test_masker_reference_is_not_spoiled_by_talking_and_it_can_be_switched_off():
    quiet = _room(12.0)
    talk = quiet.copy()
    talk[2 * FS : 3 * FS] += synth_speech(FS, 1.0)[:FS] * 30  # a word during the measurement
    a = _mask(Masker(FS, level_db=20.0, learn=5.0), quiet)
    b = _mask(Masker(FS, level_db=20.0, learn=5.0), talk)
    assert abs(_db(a[8 * FS :]) - _db(b[8 * FS :])) < 1.5

    masker = Masker(FS, learn=2.0)
    _mask(masker, _room(4.0))
    masker.enabled = False
    assert rms(_mask(masker, _room(5.0))[4 * FS :]) < 1e-6


def test_masker_follow_mode_tracks_the_room_and_ignores_the_voice():
    x = np.concatenate([_room(8.0, 1e-3), _room(10.0, 1e-4, seed=6)])
    y = _mask(Masker(FS, level_db=20.0, follow=True, release=3.0, learn=2.0), x)
    assert 15 < _db(y[5 * FS : 8 * FS]) - _db(y[15 * FS : 18 * FS]) < 25

    x = _room(14.0)
    x[8 * FS : 10 * FS] += synth_speech(FS, 2.0)[: 2 * FS] * 30  # talking: far louder than the room
    y = _mask(Masker(FS, level_db=20.0, follow=True, learn=2.0), x)
    assert abs(_db(y[10 * FS : 12 * FS]) - _db(y[6 * FS : 8 * FS])) < 2.0

    # following is refused the levels at which the microphone hears the headphones
    assert Masker(FS, level_db=45.0, follow=True).max_level_db == Masker.FOLLOW_MAX_DB
