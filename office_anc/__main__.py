"""Command line:  python -m office_anc <devices|check|calibrate|run|mask|simulate>"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from .config import DEFAULT_PATH, Config

MIN_PROBE_DB = 16.0  # below this the latency reading is not trusted

try:  # single-key control on Windows
    import msvcrt
except ImportError:  # pragma: no cover - other platforms: Ctrl+C only
    msvcrt = None


def _audio_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--in", dest="input_device", help="microphone (number or part of its name)")
    p.add_argument("--out", dest="output_device", help="headphones (number or part of their name)")
    p.add_argument("--fs", type=int, help="sample rate (default: the device's own)")
    p.add_argument("--block-ms", type=float, help="block size in ms (default 2)")
    p.add_argument("--exclusive", action=argparse.BooleanOptionalAction, default=None,
                   help="WASAPI exclusive mode (the default): far lower latency, but while it "
                        "runs the headset plays no sound from other programs. "
                        "--no-exclusive goes through the Windows mixer instead")
    p.add_argument("--latency", help="'low', 'high' or seconds (default low)")


def _apply_audio_args(cfg: Config, args: argparse.Namespace) -> Config:
    """Config with the command-line audio options applied and devices resolved."""
    import sounddevice as sd

    from .engine import resolve_device

    new = replace(cfg)
    if args.input_device is not None:
        new.input_device = args.input_device
    if args.output_device is not None:
        new.output_device = args.output_device
    devices = sd.query_devices()
    in_idx = resolve_device(new.input_device, "input")
    out_idx = resolve_device(new.output_device, "output")
    new.input_device = devices[in_idx]["name"]
    new.output_device = devices[out_idx]["name"]
    if args.fs:
        new.fs = args.fs
    elif cfg.loop is None and cfg.feedback is None:
        new.fs = int(devices[out_idx]["default_samplerate"])
    new.decim = max(1, round(new.fs / 2000))
    if args.block_ms:
        new.block = new.decim * max(1, round(args.block_ms * 1e-3 * new.fs / new.decim))
    elif new.block % new.decim:
        new.block = new.decim * max(1, round(2e-3 * new.fs / new.decim))
    if args.exclusive is not None:
        new.exclusive = args.exclusive
    if args.latency is not None:
        new.latency = args.latency if args.latency in ("low", "high") else float(args.latency)
    if not new.same_audio_setup(cfg) and (cfg.loop or cfg.feedback):
        print("! The audio settings changed: the old calibrations no longer apply and are dropped.")
        new.loop = new.feedback = None
        new.loop_quality = new.feedback_quality = 0.0
        new.loop_latency = new.feedback_latency = None
    return new


class _SingleInstance:
    """Lets only one copy of a command run at a time on this computer."""

    def __init__(self, name: str):
        self.acquired = True
        self._handle = self._file = None
        if sys.platform == "win32":
            import ctypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateMutexW.restype = ctypes.c_void_p
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            self._close = kernel32.CloseHandle
            self._handle = kernel32.CreateMutexW(None, False, f"Local\\office_anc_{name}")
            if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
                self.acquired = False
        else:
            import fcntl
            import tempfile

            self._file = open(Path(tempfile.gettempdir()) / f"office_anc_{name}.lock", "w")
            try:
                fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self.acquired = False

    def close(self) -> None:
        if self._handle:
            self._close(self._handle)
            self._handle = None
        if self._file:
            self._file.close()
            self._file = None


def _save_fields(path: Path, **fields) -> None:
    """Update a few stored settings without saving this run's other options."""
    saved = Config.load(path)
    for key, value in fields.items():
        setattr(saved, key, value)
    saved.save(path)


# -- commands ---------------------------------------------------------------


def cmd_devices(args: argparse.Namespace) -> int:
    from .engine import list_devices

    print(list_devices())
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Open the stream: does it work, how loud is the room, CPU load, latency."""
    import numpy as np

    from .engine import DuplexEngine

    cfg = _apply_audio_args(Config.load(args.config), args)
    power = []

    def process_d(x_d):
        power.append(float(np.mean(x_d**2)))
        return np.zeros(len(x_d))

    latency = None
    with DuplexEngine(cfg, process_d) as engine:
        print(engine.describe())
        t_end = time.time() + args.seconds
        while time.time() < t_end:
            engine.check()
            time.sleep(0.05)
        if args.latency_test:
            latency = engine.measure_latency()
    level = 10 * np.log10(max(1e-20, float(np.mean(power[len(power) // 4:]))))
    print(f"  microphone level ({cfg.f_lo:.0f}-{cfg.f_hi:.0f} Hz): {level:.1f} dBFS")
    print(f"  processing load: {100 * engine.load:.0f}% of the available time, "
          f"audio drop-outs: {engine.xruns}")
    if engine.xruns > 2:
        print("  ! There are drop-outs: try a larger --block-ms (e.g. 8).")
    if latency:
        unsure = "" if latency[1] >= MIN_PROBE_DB else "   ! unsure: the microphone did not hear the headphone"
        print(f"  sound card round trip: {latency[0]:.1f} ms{unsure}")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from .engine import measure_path

    cfg = _apply_audio_args(Config.load(args.config), args)
    aim = args.aim if args.aim is not None else (60.0 if args.position == "ear" else 0.0)
    # worn: the leak is faint and the test sound is in your ears, so measure longer
    periods = args.periods or (5 if args.position == "ear" else 12)
    if args.position == "ear":
        print("EAR calibration: take the headset off and bring the microphone into the\n"
              "ear cushion of one headphone, where your ear would be.")
    else:
        print("WORN calibration: wear the headset normally, with the microphone where it\n"
              "will be while you work. Do not speak.")
    if aim:
        print(f"You will hear a low hum. Move the microphone until the hum makes ONE SHORT\n"
              f"PAUSE: the position is good. Hold still for 13 more seconds: 10 of hum and\n"
              f"a short hiss at the end. (Waiting up to {aim:.0f} s for the position.)")
    else:
        print(f"You will hear a low hum for about {2 * periods:.0f} seconds, then a short hiss.")
    if not args.yes:
        for k in (3, 2, 1):
            print(f"  starting in {k}...", end="\r", flush=True)
            time.sleep(1)
        print(" " * 30, end="\r")

    model, quality, level_db, xruns, session, latency, psr = measure_path(
        cfg, periods=periods, level=args.level, aim_seconds=aim, on_start=lambda e: print(e.describe(), flush=True))
    if aim:
        import math
        print(f"  position found   : signal {10 * math.log10(session.best / session.base):+.0f} dB "
              "above the room noise")
    delay_ms = 1e3 * model.delay_samples() / cfg.fs_d
    print(f"  loop delay       : {delay_ms:.1f} ms")
    print(f"  loop gain        : {model.gain():.3f}   (level at the microphone {level_db:.1f} dBFS)")
    print(f"  fit quality      : {100 * quality:.0f}%   audio drop-outs: {xruns}")
    timed = psr >= MIN_PROBE_DB
    print(f"  card round trip  : {latency:.1f} ms" if timed else
          "  card round trip  : ! not measured reliably (the microphone did not hear the hiss)")

    if args.position == "ear":
        if quality < 0.5 and not args.force:
            print("\nThe measurement is not reliable and was NOT saved. Check that the microphone\n"
                  "touches the headphone, that the Windows volume is not very low, and that the\n"
                  "right devices are selected (python -m office_anc devices).")
            return 1
        cfg.loop, cfg.loop_quality = model.to_dict(), quality
        cfg.loop_latency = latency if timed else None
        if not cfg.exclusive:
            print("  Note: through the Windows mixer the latency is so large that only steady\n"
                  "  tones can be cancelled. Without --no-exclusive it drops a lot.")
    else:
        # A fit to pure room noise already "explains" 15-30% of it, so anything
        # below 40% is not a leak that can be told apart from the room.
        if quality < 0.4:
            cfg.feedback, cfg.feedback_quality, cfg.feedback_latency = None, quality, None
            print("  The leak from the headphone into the microphone is too faint to measure\n"
                  "  (weaker than the room): no correction is needed or stored.")
        else:
            cfg.feedback, cfg.feedback_quality = model.to_dict(), quality
            cfg.feedback_latency = latency if timed else None
    cfg.save(args.config)
    print(f"Saved to {args.config}.")
    if cfg.loop is None:
        print("Next step:  python -m office_anc calibrate ear")
    elif cfg.feedback is None and args.position == "ear":
        print("Next step:  python -m office_anc run   (optional before it: python -m office_anc calibrate worn)")
    else:
        print("Ready:  python -m office_anc run")
    return 0


GAIN_STEP = 10 ** (1 / 20)  # the + / - keys move the anti-noise level by 1 dB
DEMO_LEVELS = (-12, -6, 0, 6, 12)  # dB, for run --demo
DEMO_LEARN, DEMO_ON, DEMO_OFF = 20.0, 8.0, 4.0  # seconds


def cmd_run(args: argparse.Namespace) -> int:
    import math

    from .dsp import PathModel, PredictiveCanceller
    from .engine import DuplexEngine

    cfg = _apply_audio_args(Config.load(args.config), args)
    loop, feedback = cfg.loop_model(), cfg.feedback_model()
    if loop is None and feedback is not None and args.loop_from_worn:
        loop = PathModel(feedback.offset, feedback.taps * args.loop_from_worn)
        print(f"! No ear calibration: assuming loop = leak x {args.loop_from_worn:g}. "
              "Set the level with + / -.")
    if loop is None:
        print("There is no calibration. Run first:  python -m office_anc calibrate ear")
        return 1
    if args.gain is not None:
        cfg.gain = args.gain
    if args.trim is not None:
        cfg.trim = args.trim

    silence = lambda x_d: 0.0 * x_d  # noqa: E731 - until the canceller is ready
    ms_per_step = PredictiveCanceller.TRIM_MS
    live = sys.stdout.isatty()

    with DuplexEngine(cfg, silence) as engine:
        print(engine.describe())
        # The stream's round trip differs by a millisecond or two every time it
        # is opened: measure it now and move the calibrated responses to match.
        if cfg.loop_latency is not None and not args.no_latency_test:
            print("  measuring the latency (short hiss)...", end="", flush=True)
            latency, psr = engine.measure_latency()
            measured = psr >= MIN_PROBE_DB
            if measured:
                _save_fields(args.config, last_latency=latency)
            elif cfg.last_latency is not None:
                latency = cfg.last_latency
            if measured or cfg.last_latency is not None:
                acoustic = 1e3 * cfg.mic_distance_cm / 100 / 343.0  # cup -> worn microphone
                shift = latency - acoustic - cfg.loop_latency
                loop = loop.delayed(shift * 1e-3 * cfg.fs_d)
                if feedback is not None and cfg.feedback_latency is not None:
                    feedback = feedback.delayed((latency - cfg.feedback_latency) * 1e-3 * cfg.fs_d)
                print(f"\r  sound card: {latency:.1f} ms {'now' if measured else '(last known)'}, "
                      f"{cfg.loop_latency:.1f} ms when calibrated -> moved by {shift:+.1f} ms      ")
                if not measured:
                    print("  ! The microphone did not hear the hiss, so this is the value from the last\n"
                          "    run and can be off by 1-2 ms. Start again for an exact timing.")
            else:
                raise RuntimeError(
                    "The latency could not be measured: the microphone did not hear the hiss.\n"
                    "Wear the headset normally (or hold the microphone near a headphone), check the\n"
                    "Windows volume, and start again.")
        elif cfg.loop_latency is None:
            print("  ! Old calibration without a latency reference: the timing can be off by\n"
                  "    1-2 ms. Run again:  python -m office_anc calibrate ear")

        canc = PredictiveCanceller(
            loop, feedback, fs_d=cfg.fs_d, taps=max(8, round(args.taps_ms * 1e-3 * cfg.fs_d)),
            mu=args.mu, gain=cfg.gain, max_out=args.max_out, guard_db=args.guard_db)
        canc.set_trim(cfg.trim)
        engine.process_d = canc.process
        print(f"  loop      : {1e3 * loop.delay_samples() / cfg.fs_d:.1f} ms"
              f"{'' if feedback else '   (no leak correction)'}")
        print("\nKeys:  space = on/off (compare)   + / - = anti-noise level\n"
              "       [ / ] = timing   r = restart   s = save   q = quit\n")
        t_status = 0.0
        t_end = time.time() + args.seconds if args.seconds else None
        # --demo: no keys needed.  Learn quietly, then step the anti-noise level
        # up, each step a few seconds on and a few seconds off for comparison.
        demo = []
        if args.demo:
            canc.enabled = False
            t = time.time() + DEMO_LEARN
            print(f"Demo: learning the room for {DEMO_LEARN:.0f} s without playing anything...")
            for level_db in DEMO_LEVELS:
                demo += [(t, level_db, True), (t + DEMO_ON, level_db, False)]
                t += DEMO_ON + DEMO_OFF
            t_end = t
        try:
            while t_end is None or time.time() < t_end:
                engine.check()
                while demo and time.time() >= demo[0][0]:
                    _, level_db, on = demo.pop(0)
                    canc.gain, canc.enabled = 10 ** (level_db / 20), on
                    print(f"{chr(10) if live else ''}>>> anti-noise {'ON  at ' + format(level_db, '+d') + ' dB' if on else 'OFF'}")
                while msvcrt and live and msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ("q", "Q", "\x1b"):
                        raise KeyboardInterrupt
                    if key == " ":
                        canc.enabled = not canc.enabled
                    elif key in "+=":
                        canc.gain = min(8.0, max(canc.gain, 0.01) * GAIN_STEP)
                    elif key in "-_":
                        canc.gain = max(0.01, canc.gain / GAIN_STEP)
                    elif key == "]":
                        canc.set_trim(canc.trim + 1)
                    elif key == "[":
                        canc.set_trim(canc.trim - 1)
                    elif key in "rR":
                        canc.reset()
                    elif key in "sS":
                        cfg.gain, cfg.trim = canc.gain, canc.trim
                        cfg.save(args.config)
                if time.time() - t_status > (0.25 if live else 2.0):
                    t_status = time.time()
                    state = "ON " if canc.enabled else "OFF"
                    if canc.guard_active:
                        state = "VOICE"
                    level = f"{20 * math.log10(canc.gain):+.0f} dB" if canc.gain > 0 else "off"
                    print(f"{chr(13) if live else ''}[{state}] in {canc.in_db:6.1f} dB"
                          f" | predicted {canc.predicted_reduction_db:+5.1f} dB ({100 * canc.confidence:3.0f}%)"
                          f" | out {canc.out_db:6.1f} dB | level {level}"
                          f" | timing {canc.trim * ms_per_step:+.1f} ms"
                          f" | CPU {100 * engine.load:3.0f}% | drop-outs {engine.xruns}"
                          f"{' | restarts ' + str(canc.trips) if canc.trips else ''}   ",
                          end="" if live else "\n", flush=True)
                time.sleep(0.03)
        except KeyboardInterrupt:
            pass
        print("\nStopped.")
    return 0


def cmd_mask(args: argparse.Namespace) -> int:
    """Hide the room's music under a steady noise of the same colour."""
    # Two maskers would hear each other through the microphone and push each
    # other up to the ceiling.
    only = _SingleInstance("mask")
    if not only.acquired:
        only.close()
        raise RuntimeError(
            "The masker is already running in another window. Close that one first "
            "(press q in it): two copies would hear each other and keep getting louder.")
    try:
        return _mask(args)
    finally:
        only.close()


def _mask(args: argparse.Namespace) -> int:
    from .dsp import Masker
    from .engine import DuplexEngine, OutputEngine

    cfg = Config.load(args.config)
    # Timing does not matter for masking, so it goes through the Windows mixer
    # by default (other programs keep playing on the headset), with a second
    # of sound queued ahead: from a console window in the background Windows
    # was measured holding the audio thread back for up to 120 ms at a time.
    stream = replace(cfg, exclusive=bool(args.exclusive),
                     latency=cfg.latency if args.exclusive else 1.0,
                     block=cfg.decim * max(1, round(20e-3 * cfg.fs / cfg.decim)))
    if args.input_device is not None:
        stream.input_device = args.input_device
    if args.output_device is not None:
        stream.output_device = args.output_device
    reference = None
    if cfg.mask_shape and cfg.mask_room_db is not None and not args.relearn:
        reference = (cfg.mask_shape, cfg.mask_room_db)
    masker = Masker(
        cfg.fs,
        level_db=cfg.mask_level_db if args.level is None else args.level,
        tilt_db=cfg.mask_tilt_db if args.tilt is None else args.tilt,
        ceiling_db=args.ceiling, learn=args.learn, reference=reference, follow=args.follow,
        guard_db=args.guard_db, release=args.release)
    live = sys.stdout.isatty()
    t_end = time.time() + args.seconds if args.seconds else None
    log = open(args.log, "a", encoding="utf-8") if args.log else None
    drop_outs = 0  # over the whole run, across the streams it opens
    first = True

    def note(text: str) -> None:
        if log:
            log.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")
            log.flush()

    def keys() -> None:
        while msvcrt and live and msvcrt.kbhit():
            key = msvcrt.getwch()
            if key in ("q", "Q", "\x1b"):
                raise KeyboardInterrupt
            if key == " ":
                masker.enabled = not masker.enabled
            elif key in "+=":
                masker.level_db = min(masker.max_level_db, masker.level_db + 1)
            elif key in "-_":
                masker.level_db = max(0.0, masker.level_db - 1)
            elif key == "]":
                masker.tilt_db = min(6.0, masker.tilt_db + 1)
            elif key == "[":
                masker.tilt_db = max(-12.0, masker.tilt_db - 1)
            elif key in "mM" and not masker.learning:
                masker.relearn()
            elif key in "sS":
                _save_fields(args.config, mask_level_db=masker.level_db,
                             mask_tilt_db=masker.tilt_db)

    note(f"start: level {masker.level_db:+.0f} dB, colour {masker.tilt_db:+.0f} dB/oct"
         f"{', following the room' if masker.follow else ''}")
    try:
        while t_end is None or time.time() < t_end:
            # The microphone is opened only while it is needed: to measure the
            # room, or all the time with --follow.  Otherwise the noise plays
            # on an output-only stream, which has nothing to fall out of step with.
            listening = masker.follow or masker.learning
            if listening:
                engine = DuplexEngine(stream, lambda x_d: 0.0 * x_d)
                engine.raw = masker.process
            else:
                engine = OutputEngine(stream, masker.render)
            with engine:
                if first:
                    first = False
                    print(engine.describe())
                    if masker.learning:
                        print(f"\nListening to the room for {masker.learn:.0f} seconds before playing "
                              "anything, to learn\nhow the music sounds. Keep the headset on and stay quiet.")
                    else:
                        print("\nUsing the room measurement saved earlier (m or --relearn measures again).")
                    if masker.follow and masker.level_db > masker.max_level_db:
                        print(f"Following the room is limited to +{masker.max_level_db:.0f} dB: above "
                              "that the microphone hears the headphones.")
                    print("\nKeys:  space = on/off (compare)   + / - = noise level   "
                          "[ / ] = darker / brighter\n"
                          "       m = measure the room again   s = save   q = quit\n")
                t_status = t_log = 0.0
                switch_at = None
                while t_end is None or time.time() < t_end:
                    engine.check()
                    keys()
                    if masker.new_reference:
                        masker.new_reference = False
                        shape, room_db = masker.reference
                        _save_fields(args.config, mask_shape=shape, mask_room_db=room_db)
                        print(f"{chr(10) if live else ''}Room measured at {room_db:.1f} dBFS and saved.")
                        note(f"room measured at {room_db:.1f} dBFS")
                    now = time.time()
                    if now - t_status > (0.5 if live else 2.0):
                        t_status = now
                        state = ("LISTEN" if masker.learning else "VOICE" if masker.voice
                                 else "ON " if masker.enabled else "OFF")
                        heard = (f"mic {masker.mic_db:6.1f} dB" if masker.learning and listening
                                 else f"room {masker.room_db:6.1f} dB")
                        print(f"{chr(13) if live else ''}[{state}] {heard}"
                              f" | noise {masker.out_db:6.1f} dB"
                              f" | level {min(masker.level_db, masker.max_level_db):+.0f} dB"
                              f" | colour {masker.tilt_db:+.0f} dB/oct"
                              f" | CPU {100 * engine.load:3.0f}%"
                              f" | drop-outs {drop_outs + engine.xruns}   ",
                              end="" if live else "\n", flush=True)
                    if log and now - t_log > 10.0:
                        if t_log:
                            gap = getattr(engine, "worst_gap", 0.0)
                            note(f"noise {masker.out_db:6.1f} dBFS | drop-outs {drop_outs + engine.xruns}"
                                 f" | longest wait between blocks {1e3 * gap:4.0f} ms"
                                 f" | CPU {100 * engine.load:3.0f}%"
                                 f"{' | listening' if listening else ''}")
                            if hasattr(engine, "worst_gap"):
                                engine.worst_gap = 0.0
                        t_log = now
                    # change streams when the need for the microphone changes;
                    # going to the microphone, first let the noise fade out
                    if (masker.follow or masker.learning) != listening:
                        if listening:
                            break
                        switch_at = switch_at or now + 1.5
                        if now >= switch_at:
                            break
                    time.sleep(0.03)
                drop_outs += engine.xruns
    except KeyboardInterrupt:
        pass
    finally:
        note(f"stop: drop-outs {drop_outs}")
        if log:
            log.close()
    print("\nStopped.")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    from .simulate import report

    print(report(args.latency_ms, seconds=args.seconds, wav=args.wav))
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        prog="python -m office_anc",
        description="Active cancelling of office background music by prediction (anti-noise).")
    parser.add_argument("--config", type=Path, default=DEFAULT_PATH,
                        help="settings file (default anc_config.json)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("devices", help="list the audio devices").set_defaults(func=cmd_devices)

    p = sub.add_parser("check", help="quiet check of devices, level and load")
    _audio_args(p)
    p.add_argument("--seconds", type=float, default=3.0)
    p.add_argument("--latency-test", action="store_true",
                   help="also measure the sound card's round trip (plays a short hiss)")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("calibrate", help="measure the latency and the response")
    p.add_argument("position", choices=["ear", "worn"],
                   help="ear: microphone at the ear cup · worn: headset worn normally")
    _audio_args(p)
    p.add_argument("--level", type=float, default=0.2, help="loudness of the test sound, 0..1")
    p.add_argument("--aim", type=float, metavar="SECONDS",
                   help="wait until the microphone hears the headphone clearly "
                        "(default 60 for ear, 0 for worn)")
    p.add_argument("--periods", type=int, help="length of the measurement in 2-second periods "
                                               "(default 5 for ear, 12 for worn)")
    p.add_argument("--yes", action="store_true", help="no countdown")
    p.add_argument("--force", action="store_true", help="save even a poor measurement")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("run", help="cancel in real time")
    _audio_args(p)
    p.add_argument("--gain", type=float, help="anti-noise level as a factor (1 = as calibrated)")
    p.add_argument("--trim", type=int, help="timing correction in steps of 0.1 ms")
    p.add_argument("--mu", type=float, default=0.01, help="adaptation speed")
    p.add_argument("--taps-ms", type=float, default=32.0, help="length of the predictor in ms")
    p.add_argument("--guard-db", type=float, default=18.0,
                   help="voice guard: pause when the sound jumps up by this many dB (0 = off)")
    p.add_argument("--max-out", type=float, default=0.5, help="output ceiling, 0..1")
    p.add_argument("--seconds", type=float, default=0.0, help="stop by itself after this long")
    p.add_argument("--demo", action="store_true",
                   help="no keys: step the anti-noise level up by itself, on and off, for 80 s")
    p.add_argument("--no-latency-test", action="store_true",
                   help="do not measure the latency at start-up (no hiss)")
    p.add_argument("--loop-from-worn", type=float, default=0.0, metavar="RATIO",
                   help="if an ear calibration is impossible: loop = leak x RATIO (e.g. 10)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("mask", help="hide the music under a steady noise of the same colour")
    p.add_argument("--in", dest="input_device", help="microphone (number or part of its name)")
    p.add_argument("--out", dest="output_device", help="headphones (number or part of their name)")
    p.add_argument("--level", type=float,
                   help="noise level in dB above the room at the microphone (default 26, or as saved)")
    p.add_argument("--tilt", type=float,
                   help="colour in dB per octave, negative = darker (default -3, or as saved)")
    p.add_argument("--ceiling", type=float, default=-20.0,
                   help="the noise never gets louder than this many dBFS (default -20)")
    p.add_argument("--guard-db", type=float, default=15.0,
                   help="with --follow: ignore sound that jumps up by this many dB, such as your voice")
    p.add_argument("--relearn", action="store_true",
                   help="measure the room again at start instead of using the saved measurement")
    p.add_argument("--learn", type=float, default=8.0, metavar="SECONDS",
                   help="how long to listen to the room when measuring it (default 8)")
    p.add_argument("--follow", action="store_true",
                   help="follow the room's loudness instead of holding the noise steady "
                        "(only up to +30 dB: above that the microphone hears the headphones)")
    p.add_argument("--release", type=float, default=60.0, metavar="SECONDS",
                   help="with --follow: how slowly the noise sinks when the room gets quieter")
    p.add_argument("--exclusive", action="store_true",
                   help="open the headset in exclusive mode (other programs go silent); not needed")
    p.add_argument("--log", type=Path, metavar="FILE",
                   help="append a line every 10 seconds to this file: level, drop-outs, timing")
    p.add_argument("--seconds", type=float, default=0.0, help="stop by itself after this long")
    p.set_defaults(func=cmd_mask)

    p = sub.add_parser("simulate", help="simulation without a sound card")
    p.add_argument("--latency-ms", type=float, nargs="+", default=[5, 10, 20, 40])
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--wav", help="your own WAV file instead of synthetic signals")
    p.set_defaults(func=cmd_simulate)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 130
    except Exception as exc:  # readable message instead of a traceback
        print(f"\nError: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
