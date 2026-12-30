# remove-offices-noise

Software active noise cancelling for background office music, using an ordinary
PC headset. The program listens to the room through the headset microphone and
plays the **opposite sound** (anti-noise) in the headphones, so the music gets
weaker at the ear. Speech is left alone on purpose.

Cancelling only reaches the low notes. For everything else there is a second
mode, **masking**: a soft noise in the colour of the music that follows its
loudness and hides it.

Windows, Python 3.10+.

## How it works

Sound needs less than a millisecond to travel from the microphone to the ear.
A sound card needs 15 to 120 ms to pass a sample from the microphone to the
headphones. Simply inverting the microphone signal would deliver the anti-noise
late, and it would sound like an echo.

So the program **predicts**:

1. **It measures the latency.** Calibration plays a test signal and measures
   exactly how late and how coloured the sound arrives on the way
   program → sound card → headphone → microphone.
2. **It keeps learning a predictor.** An adaptive filter (modified filtered-x
   NLMS) learns what the music will be *as many milliseconds ahead as the
   latency* and plays the inverse of that prediction, so the anti-noise arrives
   on time.
3. **It measures the latency again at every start.** The round trip of the
   sound card changes by a millisecond or two every time the stream is opened.
   A short hiss at start-up measures it, and the calibrated response is moved
   by the difference (fractions of a sample included).
4. **It works only at 40–400 Hz.** That is where prediction is possible and
   where headphones block the least.
5. **It leaves speech alone.** Speech is not predictable, so the predictor does
   not catch it. A confidence figure turns the anti-noise down by itself when
   the prediction misses, and a voice guard freezes it while you talk.
6. **It removes its own sound from the microphone signal**, so it cannot howl.

## What to expect

Prediction works better the steadier the sound and the lower the latency. The
table is from the built-in simulation (`python -m office_anc simulate`), which
runs the very same calibration and cancelling code on a simulated headset.
Negative = quieter.

| Sound | Latency | 40–120 Hz | 120–250 Hz | 250–400 Hz | Total |
|---|---|---|---|---|---|
| Steady hum (50 Hz + harmonics) | 5 ms | −47 dB | −33 dB | −19 dB | −34 dB |
| | 20 ms | −45 dB | −31 dB | −20 dB | −35 dB |
| | 40 ms | −45 dB | −32 dB | −27 dB | −39 dB |
| Music (bass, chords, drums, reverb) | 5 ms | −4.9 dB | −2.1 dB | −0.7 dB | −3.0 dB |
| | 10 ms | −3.6 dB | −1.9 dB | −0.1 dB | −2.5 dB |
| | 20 ms | −3.2 dB | −2.5 dB | −0.3 dB | −2.3 dB |
| | 40 ms | −2.8 dB | −2.1 dB | −0.3 dB | −2.1 dB |
| Speech | 5–40 ms | −0.2 to +0.6 dB | −0.3 to +0.9 dB | −0.3 to +0.4 dB | 0.0 dB |

In plain words: steady hums and held notes almost disappear, even at high
latency. In ordinary music the hits and note changes cannot be predicted, so
the reduction is a few dB in the bass. Everything above 400 Hz is unchanged.

### Measured on a Microsoft LifeChat LX-3000

| What | Result |
|---|---|
| Round trip through the Windows mixer (shared mode) | 122 ms |
| Round trip in WASAPI exclusive mode | 19–23 ms with 4 ms blocks, 18–20 ms with 2 ms blocks; different at every start |
| Whole loop including the program's filters | about 22 ms with 2 ms blocks |
| Room music at the boom microphone, 40–120 Hz | −97 dBFS (nothing there) |
| Room music at the boom microphone, 120–400 Hz | about −68 dBFS, close to the microphone's own noise |
| Leak from the worn headphone back into the microphone, 40–400 Hz | below −58 dB, too faint to measure |
| Reduction on a 45 s recording of that music, 40–400 Hz, at 22–25 ms | −2.2 to −2.9 dB at best (ear and microphone hearing the same) |

Exclusive mode is what makes the timing workable, so it is the default. The
weak point on this headset is the microphone: it is a close-talk microphone
that picks up little of the room below 400 Hz, and the program can only cancel
what the microphone hears.

## Install

```powershell
git clone https://github.com/ThanasisSoftwareDeveloper/remove-offices-noise.git
```
```powershell
cd remove-offices-noise
```
```powershell
python -m pip install -r requirements.txt
```

## Use

**1. Find the devices**

```powershell
python -m office_anc devices
```

**2. Check** (shows microphone level, load and the sound card's round trip;
plays a short hiss)

```powershell
python -m office_anc check --in LifeChat --out LifeChat --latency-test
```

**3. Ear calibration.** Take the headset off and bring the microphone to the
ear cushion of one headphone, where your ear would be, as close as it gets.

You hear a low hum. Move the microphone until the hum makes **one short
pause**: the position is good. Hold still for 13 more seconds: 10 of hum, then
a short hiss. The program waits up to 60 seconds for the position (`--aim`).

```powershell
python -m office_anc calibrate ear --in LifeChat --out LifeChat
```

**4. Worn calibration (optional).** Wear the headset normally, microphone in
its working position, without speaking. It measures how much of the anti-noise
leaks back into the microphone (about 25 seconds of low hum). If the leak is too
faint to measure, nothing is stored and no correction is needed.

```powershell
python -m office_anc calibrate worn
```

**5. Run it**

```powershell
python -m office_anc run
```

While it runs the headset plays no sound from other programs (exclusive mode).

| Key | What it does |
|---|---|
| space | on/off, to compare with and without |
| `+` / `-` | anti-noise level, 1 dB a step |
| `[` / `]` | timing: earlier / later, 0.1 ms a step |
| `r` | restart the predictor |
| `s` | save level and timing |
| `q` | quit |

The status line shows the input level, the reduction the model predicts (with
its confidence), the output level, CPU load and audio drop-outs.

Settings and calibrations are stored in `anc_config.json`. A calibration stays
valid when you change the block size; a different device, sample rate or
shared/exclusive mode needs a new one.

## Masking mode

```powershell
python -m office_anc mask
```

The first time, it listens to the room for 8 seconds without playing anything
and keeps what it heard: the music's spectrum in half-octave bands from 125 Hz
to 8 kHz, and its level at the microphone. Then the headphones play a noise
with that spectrum, a set number of dB louder than the room was, and hold it
steady. The measurement is saved, so later starts play at once.

- It does not keep listening while it plays. A headset microphone hears the
  headphones too (on the LX-3000 mostly at 2–5 kHz), so a masker that follows
  the microphone ends up following itself: it drifts louder and changes
  colour. Press `m` (or start with `--relearn`) to measure the room again;
  the noise fades out for about ten seconds while it listens.
- Timing does not matter here, so it runs through the Windows mixer with
  a second of sound queued ahead: other programs keep playing on the
  headset, no calibration is needed, and a busy computer does not make the
  noise click. The keys therefore act about a second later. The microphone is open only while the room is
  being measured; the noise itself plays on an output-only stream.
- A word or a cough during the measurement does not spoil it (it takes the
  median over time).
- The noise never exceeds `--ceiling` (−20 dBFS by default).
- Only one masker runs at a time: a second copy refuses to start, because
  two would hear each other and keep getting louder.

| Key | What it does |
|---|---|
| space | on/off, to compare |
| `+` / `-` | noise level, 1 dB a step |
| `[` / `]` | darker / brighter noise, 1 dB per octave a step |
| `m` | measure the room again |
| `s` | save level and colour |
| `q` | quit |

`mask --log mask.log` appends a line every 10 seconds with the level, the
number of drop-outs and the longest wait between audio blocks, to check
afterwards whether the sound broke up.

Without the keyboard: `mask --level 38 --tilt -4`. Raise the level until the
music is no longer recognisable, and no further.

`mask --follow` is the adaptive variant: the noise follows the room's
loudness, up within a second and down over `--release` seconds, and ignores
your own voice. It is limited to +30 dB, because above that the microphone
hears the headphones.

## If it does not cancel enough

- **Hands-free level test:** `run --demo` learns for 20 seconds, then steps the
  anti-noise level from −12 to +12 dB by itself, 8 seconds on and 4 off at each
  step, so you can hear at which level (if any) the music changes.
- **Level and timing by ear:** with music playing, press `+` `-` and `[` `]`
  until it sounds quietest, then `s`. If the microphone could not go right
  inside the ear cushion during calibration, the calibrated level is too loud:
  start low (`run --gain 0.25`) and raise it.
- **Drop-outs:** if the status line counts drop-outs, use larger blocks
  (`--block-ms 4`); it costs one to two milliseconds of latency.
- **Through the Windows mixer:** `--no-exclusive` lets other programs keep
  playing, but at around 120 ms only steady hums can be cancelled.
- **If exclusive mode does not open:** close whatever else is playing or
  recording on the headset (calls, music, browser tabs).
- **If the music is mostly above 400 Hz** (small speakers, radio): cancelling
  cannot reach it. Use the masking mode.
- **If the microphone cannot reach the headphone at all:** do only
  `calibrate worn` and use `run --loop-from-worn 10`, setting the level by ear.
- **If it cuts out when you talk**, or you do not want the voice guard:
  `run --guard-db 0`.

## Safety

The output has a hard ceiling (`--max-out`, half of full scale by default) and
a watchdog that clears the predictor if the output sticks to the ceiling.
Always start with a low Windows volume.

## Code

| File | Contents |
|---|---|
| `office_anc/dsp.py` | rate conversion, predictor/canceller, calibration and latency maths, masker |
| `office_anc/engine.py` | real-time audio stream (PortAudio / WASAPI) |
| `office_anc/simulate.py` | simulation without a sound card, synthetic music and speech |
| `office_anc/config.py` | settings and stored calibrations |
| `office_anc/__main__.py` | command line |
| `tests/` | automatic tests (`python -m pytest`) |

Try the simulation on your own recording:

```powershell
python -m office_anc simulate --wav my_office.wav --latency-ms 10 20 40
```

## License

MIT
