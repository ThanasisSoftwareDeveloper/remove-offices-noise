"""Command line:  python -m office_anc <devices|check|calibrate|run|simulate>"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

from .config import DEFAULT_PATH, Config

try:  # single-key control on Windows
    import msvcrt
except ImportError:  # pragma: no cover - other platforms: Ctrl+C only
    msvcrt = None


def _audio_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--in", dest="input_device", help="μικρόφωνο (αριθμός ή μέρος ονόματος)")
    p.add_argument("--out", dest="output_device", help="ακουστικά (αριθμός ή μέρος ονόματος)")
    p.add_argument("--fs", type=int, help="συχνότητα δειγματοληψίας (προεπιλογή: της συσκευής)")
    p.add_argument("--block-ms", type=float, help="μέγεθος block σε ms (προεπιλογή 4)")
    p.add_argument("--exclusive", action=argparse.BooleanOptionalAction, default=None,
                   help="WASAPI exclusive mode: μικρότερη καθυστέρηση, αλλά η συσκευή "
                        "δεν παίζει ήχο από άλλα προγράμματα")
    p.add_argument("--latency", help="'low', 'high' ή δευτερόλεπτα (προεπιλογή low)")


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
        new.block = new.decim * max(1, round(4e-3 * new.fs / new.decim))
    if args.exclusive is not None:
        new.exclusive = args.exclusive
    if args.latency is not None:
        new.latency = args.latency if args.latency in ("low", "high") else float(args.latency)
    if not new.same_audio_setup(cfg) and (cfg.loop or cfg.feedback):
        print("! Άλλαξαν οι ρυθμίσεις ήχου: οι παλιές βαθμονομήσεις δεν ισχύουν πια και σβήνονται.")
        new.loop = new.feedback = None
        new.loop_quality = new.feedback_quality = 0.0
    return new


# -- commands ---------------------------------------------------------------


def cmd_devices(args: argparse.Namespace) -> int:
    from .engine import list_devices

    print(list_devices())
    return 0


def cmd_check(args: argparse.Namespace) -> int:
    """Open the stream silently: does it work, how loud is the room, CPU load."""
    import numpy as np

    from .engine import DuplexEngine

    cfg = _apply_audio_args(Config.load(args.config), args)
    power = []

    def process_d(x_d):
        power.append(float(np.mean(x_d**2)))
        return np.zeros(len(x_d))

    with DuplexEngine(cfg, process_d) as engine:
        print(engine.describe())
        t_end = time.time() + args.seconds
        while time.time() < t_end:
            engine.check()
            time.sleep(0.05)
    level = 10 * np.log10(max(1e-20, float(np.mean(power[len(power) // 4:]))))
    print(f"  στάθμη μικροφώνου ({cfg.f_lo:.0f}-{cfg.f_hi:.0f} Hz): {level:.1f} dBFS")
    print(f"  φορτίο επεξεργασίας: {100 * engine.load:.0f}% του διαθέσιμου χρόνου, "
          f"διακοπές ήχου: {engine.xruns}")
    if engine.xruns > 2:
        print("  ! Υπάρχουν διακοπές: δοκίμασε μεγαλύτερο --block-ms (π.χ. 8).")
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    from .engine import measure_path

    cfg = _apply_audio_args(Config.load(args.config), args)
    aim = args.aim if args.aim is not None else (60.0 if args.position == "ear" else 0.0)
    if args.position == "ear":
        print("Βαθμονόμηση ΑΥΤΙΟΥ: βγάλε τα ακουστικά και φέρε το μικρόφωνο μέσα στο\n"
              "μαξιλαράκι του ακουστικού, εκεί που θα ήταν το αυτί σου.")
    else:
        print("Βαθμονόμηση ΦΟΡΕΜΕΝΟΥ: φόρεσε τα ακουστικά κανονικά, με το μικρόφωνο στη\n"
              "θέση που θα έχει όταν δουλεύεις. Μη μιλάς.")
    if aim:
        print(f"Θα ακουστεί ένα χαμηλό βουητό. Μετακίνησε το μικρόφωνο μέχρι το βουητό να κάνει\n"
              f"ΜΙΑ ΜΙΚΡΗ ΠΑΥΣΗ: τότε η θέση είναι καλή. Μείνε ακίνητος για 10 δευτερόλεπτα ακόμα,\n"
              f"μέχρι να σταματήσει οριστικά. (Αναμονή θέσης έως {aim:.0f} s.)")
    else:
        print("Θα ακουστεί ένα χαμηλό βουητό για περίπου 10 δευτερόλεπτα.")
    if not args.yes:
        for k in (3, 2, 1):
            print(f"  ξεκινά σε {k}...", end="\r", flush=True)
            time.sleep(1)
        print(" " * 30, end="\r")

    model, quality, level_db, xruns, session = measure_path(
        cfg, level=args.level, aim_seconds=aim, on_start=lambda e: print(e.describe(), flush=True))
    if aim:
        import math
        print(f"  θέση βρέθηκε       : σήμα {10 * math.log10(session.best / session.base):+.0f} dB "
              "πάνω από τον θόρυβο του χώρου")
    delay_ms = 1e3 * model.delay_samples() / cfg.fs_d
    print(f"  καθυστέρηση βρόχου : {delay_ms:.1f} ms")
    print(f"  ενίσχυση βρόχου    : {model.gain():.3f}   (στάθμη στο μικρόφωνο {level_db:.1f} dBFS)")
    print(f"  ποιότητα μέτρησης  : {100 * quality:.0f}%   διακοπές ήχου: {xruns}")

    if args.position == "ear":
        if quality < 0.5 and not args.force:
            print("\nΗ μέτρηση δεν είναι αξιόπιστη και ΔΕΝ αποθηκεύτηκε. Έλεγξε ότι: το μικρόφωνο\n"
                  "ακουμπά στο ακουστικό, η ένταση των Windows δεν είναι πολύ χαμηλά, και\n"
                  "επιλέχθηκαν οι σωστές συσκευές (python -m office_anc devices).")
            return 1
        cfg.loop, cfg.loop_quality = model.to_dict(), quality
        if delay_ms > 15:
            print("  Σημείωση: πάνω από ~15 ms ακυρώνονται κυρίως οι σταθεροί τόνοι. Δοκίμασε\n"
                  "  --exclusive ή μικρότερο --block-ms για να πέσει η καθυστέρηση.")
    else:
        if quality < 0.1:
            cfg.feedback, cfg.feedback_quality = None, quality
            print("  Η διαρροή από το ακουστικό στο μικρόφωνο είναι αμελητέα: δεν χρειάζεται διόρθωση.")
        else:
            cfg.feedback, cfg.feedback_quality = model.to_dict(), quality
    cfg.save(args.config)
    print(f"Αποθηκεύτηκε στο {args.config}.")
    if cfg.loop is None:
        print("Επόμενο βήμα:  python -m office_anc calibrate ear")
    elif cfg.feedback is None and args.position == "ear":
        print("Επόμενο βήμα:  python -m office_anc calibrate worn   και μετά   python -m office_anc run")
    else:
        print("Έτοιμο:  python -m office_anc run")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from .dsp import PathModel, PredictiveCanceller
    from .engine import DuplexEngine

    cfg = _apply_audio_args(Config.load(args.config), args)
    loop, feedback = cfg.loop_model(), cfg.feedback_model()
    if loop is None and feedback is not None and args.loop_from_worn:
        loop = PathModel(feedback.offset, feedback.taps * args.loop_from_worn)
        print(f"! Χωρίς βαθμονόμηση αυτιού: υποθέτω βρόχο = διαρροή x {args.loop_from_worn:g}. "
              "Ρύθμισε την ένταση με + / -.")
    if loop is None:
        print("Δεν υπάρχει βαθμονόμηση. Τρέξε πρώτα:  python -m office_anc calibrate ear")
        return 1
    if args.gain is not None:
        cfg.gain = args.gain
    if args.trim is not None:
        cfg.trim = args.trim

    canc = PredictiveCanceller(
        loop, feedback, fs_d=cfg.fs_d, taps=max(8, round(args.taps_ms * 1e-3 * cfg.fs_d)),
        mu=args.mu, gain=cfg.gain, max_out=args.max_out, guard_db=args.guard_db)
    canc.set_trim(cfg.trim)
    ms_per_step = 1e3 / cfg.fs_d

    with DuplexEngine(cfg, canc.process) as engine:
        print(engine.describe())
        print(f"  βρόχος    : {1e3 * loop.delay_samples() / cfg.fs_d:.1f} ms"
              f"{'' if feedback else '   (χωρίς διόρθωση διαρροής)'}")
        print("\nΠλήκτρα:  διάστημα = on/off (σύγκριση)   + / - = ένταση αντι-ήχου\n"
              "          [ / ] = χρονισμός   r = επανεκκίνηση   s = αποθήκευση   q = έξοδος\n")
        t_status = 0.0
        try:
            while True:
                engine.check()
                while msvcrt and msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ("q", "Q", "\x1b"):
                        raise KeyboardInterrupt
                    if key == " ":
                        canc.enabled = not canc.enabled
                    elif key in "+=":
                        canc.gain = min(2.0, canc.gain + 0.05)
                    elif key in "-_":
                        canc.gain = max(0.0, canc.gain - 0.05)
                    elif key == "]":
                        canc.set_trim(canc.trim + 1)
                    elif key == "[":
                        canc.set_trim(canc.trim - 1)
                    elif key in "rR":
                        canc.reset()
                    elif key in "sS":
                        cfg.gain, cfg.trim = canc.gain, canc.trim
                        cfg.save(args.config)
                if time.time() - t_status > 0.25:
                    t_status = time.time()
                    state = "ON " if canc.enabled else "OFF"
                    if canc.guard_active:
                        state = "ΦΩΝΗ"
                    print(f"\r[{state}] είσοδος {canc.in_db:6.1f} dB | πρόβλεψη {canc.predicted_reduction_db:+5.1f} dB"
                          f" ({100 * canc.confidence:3.0f}%) | έξοδος {canc.out_db:6.1f} dB | ένταση {canc.gain:.2f}"
                          f" | χρονισμός {canc.trim * ms_per_step:+.1f} ms"
                          f" | CPU {100 * engine.load:3.0f}% | διακοπές {engine.xruns}"
                          f"{' | επανεκκινήσεις ' + str(canc.trips) if canc.trips else ''}   ",
                          end="", flush=True)
                time.sleep(0.03)
        except KeyboardInterrupt:
            print("\nΤέλος.")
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
        description="Ενεργή ακύρωση της μουσικής του γραφείου με πρόβλεψη (αντι-ήχος).")
    parser.add_argument("--config", type=Path, default=DEFAULT_PATH,
                        help="αρχείο ρυθμίσεων (προεπιλογή anc_config.json)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("devices", help="λίστα συσκευών ήχου").set_defaults(func=cmd_devices)

    p = sub.add_parser("check", help="σιωπηλός έλεγχος συσκευών, στάθμης και φορτίου")
    _audio_args(p)
    p.add_argument("--seconds", type=float, default=3.0)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("calibrate", help="μέτρηση καθυστέρησης και απόκρισης")
    p.add_argument("position", choices=["ear", "worn"],
                   help="ear: μικρόφωνο μέσα στο ακουστικό · worn: ακουστικά φορεμένα κανονικά")
    _audio_args(p)
    p.add_argument("--level", type=float, default=0.2, help="ένταση δοκιμαστικού ήχου 0..1")
    p.add_argument("--aim", type=float, metavar="SECONDS",
                   help="αναμονή μέχρι το μικρόφωνο να ακούει καθαρά το ακουστικό "
                        "(προεπιλογή 60 για ear, 0 για worn)")
    p.add_argument("--yes", action="store_true", help="χωρίς αντίστροφη μέτρηση")
    p.add_argument("--force", action="store_true", help="αποθήκευση ακόμα και με κακή μέτρηση")
    p.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("run", help="ακύρωση σε πραγματικό χρόνο")
    _audio_args(p)
    p.add_argument("--gain", type=float, help="ένταση αντι-ήχου (1 = όπως μετρήθηκε)")
    p.add_argument("--trim", type=int, help="διόρθωση χρονισμού σε βήματα")
    p.add_argument("--mu", type=float, default=0.05, help="ταχύτητα προσαρμογής")
    p.add_argument("--taps-ms", type=float, default=32.0, help="μήκος προβλέπτη σε ms")
    p.add_argument("--guard-db", type=float, default=18.0,
                   help="προστασία φωνής: παύση όταν ο ήχος ανεβεί απότομα τόσα dB (0 = ανενεργή)")
    p.add_argument("--max-out", type=float, default=0.5, help="ανώτατο πλάτος εξόδου 0..1")
    p.add_argument("--loop-from-worn", type=float, default=0.0, metavar="RATIO",
                   help="αν δεν γίνεται βαθμονόμηση αυτιού: βρόχος = διαρροή x RATIO (π.χ. 10)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("simulate", help="προσομοίωση χωρίς κάρτα ήχου")
    p.add_argument("--latency-ms", type=float, nargs="+", default=[5, 10, 20, 40])
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--wav", help="δικό σου αρχείο WAV αντί για συνθετικά σήματα")
    p.set_defaults(func=cmd_simulate)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("\nΔιακόπηκε.")
        return 130
    except Exception as exc:  # readable message instead of a traceback
        print(f"\nΣφάλμα: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
