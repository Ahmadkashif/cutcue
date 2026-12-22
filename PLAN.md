# PLAN: P3 Endpointer (Cutcue)

Status: waiting for approval. No build code exists yet. Numbers marked "measured" come from short checks run on 22 Dec 2026 on this machine. All others are estimates.

## a. Scope

**From the spec**

- A seeded, labelled, noisy benchmark at 20, 10, 5 and 0 dB SNR.
- Feature statistics: log-energy and zero-crossing histograms, Gaussian fits, Bayes threshold.
- A streaming energy + ZCR detector with an adaptive noise floor, hysteresis, hangover and minimum durations. It emits `speech_start` and `speech_end` events. A separate vectorised offline path must give the same answer.
- A head-to-head against WebRTC VAD (modes 0 to 3) and Silero VAD.
- An endpointing trade-off curve and a justified hangover for a phone agent.
- Autocorrelation pitch, YIN, and a tuner.
- `REPORT.md` with tables, curves and failure analysis.

**From the customer brief (wins over the spec)**

- Audience noise (ESC-50 clapping and laughing) as its own non-speech class.
- `--export-cuts`: an Audacity label track of dead-air and crowd-only spans.
- A demo on a 10-minute synthetic live-show mix. It prints minutes removed, speech cut by mistake (ms per minute) and the share of labelled dead air found, against WebRTC and Silero.

**One addition the brief forces.** Energy cannot tell loud clapping from loud speech. To label crowd-only spans I add a small crowd classifier: per-class Gaussians on a few features (level, ZCR, spectral flatness, YIN periodicity, modulation), summed into a log-likelihood ratio. It reuses the project's own statistics. I expect clapping to work and laughter to be hard, because laughter is voiced. When unsure, the cutter keeps the audio.

**Out of scope:** MUSAN, a neural VAD, the barge-in demo, prosody, and the spectral-subtraction denoiser. All are optional or stretch in the spec.

## b. Files and modules

All under `p03_endpointer/`. Subpackages follow the spec's paths.

| File | Role |
|---|---|
| `__init__.py` | Shared constants: sample rate, 10 ms label hop, paths |
| `__main__.py` | The argparse CLI |
| `sources.py` | Loads and trims FSDD, LibriSpeech, background noise and ESC-50; owns the train/test splits |
| `mixing.py` | Active-speech power, the SNR formula, joint peak scaling, measured SNR |
| `vad/bench.py` | Builds the benchmark: WAVs, 10 ms labels, segment JSON, manifest |
| `vad/features.py` | Streaming and vectorised log-energy and ZCR |
| `vad/noise_floor.py` | Causal noise-floor tracker (percentile or EMA) |
| `vad/state_machine.py` | Hysteresis, hangover, minimum durations, events |
| `vad/energy_vad.py` | `EnergyVAD(sr, frame_ms=20, ...)`, `.process(chunk)`, `.label(x)` |
| `vad/baselines.py` | WebRTC and Silero adapters on the same 10 ms grid |
| `vad/stats.py` | Histograms, Gaussian MLE, overlap, Bayes threshold |
| `vad/eval.py` | Frame metrics, segment metrics, ROC/DET, hangover sweep |
| `vad/faults.py` | The fault injections |
| `crowd/classifier.py` | Gaussian speech-vs-crowd classifier |
| `cut/liveshow.py` | Builds the 10-minute mix with exact ground truth |
| `cut/cutter.py` | Turns detections into cuts and renders the edit with short crossfades |
| `cut/labels.py` | Writes and reads Audacity label tracks |
| `cut/score.py` | Speech wrongly cut, dead air found, crowd found, minutes removed |
| `pitch/autocorr.py` | Autocorrelation (direct and FFT) and naive pitch |
| `pitch/yin.py` | YIN steps, voicing decision, median smoothing |
| `pitch/eval_pitch.py` | Synthetic and LibriSpeech pitch errors, octave breakdown |
| `pitch/tuner.py` | Note, cents and per-chunk latency |
| `live.py` | Microphone loop through `arecord` |
| `plots.py`, `report.py`, `demo.py` | Figures, `REPORT.md` from saved JSON, the guided demo |
| `tests/`, `outputs/` | Tests; captured stdout and plots |

Imported from P1: `stft.frame`, `resample.resample_to`, `filters`, `quant.snr_db` and level helpers, `io`, `player`, `console`, and the plot style.

## c. CLI

Run as `./vl -m p03_endpointer <subcommand>`. All commands take `--seed` where randomness is used.

| Subcommand | Does | Main flags |
|---|---|---|
| `demo` | The guided customer demo | `--no-pause --no-play --full --seed` |
| `bench` | Builds the benchmark | `--n-test 50 --n-dev 20 --snrs 20,10,5,0 --subset noise\|crowd\|both --gap-min-s 0.2 --gap-max-s 2.0 --crowd-level-db --crowd-overlap --force` |
| `listen` | Plays one clip and prints its labels | `--clip --no-play` |
| `stats` | Histograms, Gaussian fits, Bayes threshold | `--feature energy\|zcr --prior` |
| `vad` | Runs one file and prints events | `--input --chunk-ms`, VAD knobs, `--inject` |
| `compare` | Per-SNR table and ROC/DET | `--systems --subset --smoothing raw\|shared --workers`, VAD knobs, `--inject` |
| `endpoint` | Hangover sweep and operating point | `--hangovers 100:1000:50 --turn-gap-s 1.0 --source bench\|libri` |
| `speed` | Per-chunk time and real-time factor | `--chunk-ms` |
| `liveshow` | Builds the 10-minute mix | `--minutes 10 --snr-db --crowd-level-db --force` |
| `cut` | Finds cuts in a recording | `--input --export-cuts PATH --render PATH --system energy\|webrtc\|silero --min-dead-air-s --keep-pause-s --pad-ms --crowd-margin --no-crowd` |
| `pitch` | Pitch evaluation | `--method autocorr\|yin --yin-threshold --median --snr-db --source synth\|libri` |
| `tuner` | Note and cents | `--input --tone-hz 440 --mic --seconds` |
| `live` | Microphone to VAD events | `--seconds --chunk-ms`, VAD knobs |
| `record` | Records the owner's own voice | `--seconds --out` |
| `check-own` | Scores a hand-labelled recording | `--input --labels` |
| `report` | Rebuilds `REPORT.md` from saved results | |
| `all` | Runs everything the deck shows and saves stdout | `--only` |

**VAD knobs:** `--frame-ms --hop-ms --floor-method percentile|ema --floor-window-s --onset-db --offset-db --zcr-max --hangover-ms --min-speech-ms`.

**Fault injections (`--inject`):**

| Fault | What it shows |
|---|---|
| `fixed-threshold` | No adaptive floor: breaks when the noise level changes |
| `no-hysteresis` | One threshold: chattering events |
| `no-hangover` | Words chopped at every quiet consonant |
| `gain-jump` | A +12 dB AGC step reads as speech |
| `dc-offset` | A microphone offset distorts energy and kills ZCR |
| `babble` | Other talkers as noise: the detector fires on them |
| `wrong-rate` | 8 kHz audio read as 16 kHz |
| `snr-power-bug` | Uses 10^(SNR/20) on power, so the mix misses its target |

## d. Data and downloads

**No downloads needed.** Everything is already in `./data`:

| Set | Use | Licence |
|---|---|---|
| FSDD (3,000 clips, 6 speakers, 8 kHz; measured) | Benchmark speech | CC BY-SA 4.0 |
| Speech Commands `_background_noise_` (6 files, 60 to 95 s each; measured) | Background noise | CC BY 4.0 |
| ESC-50 clapping and laughing (40 + 40 five-second clips; measured) | Audience noise | CC BY-NC, never committed |
| LibriSpeech dev-clean (40 speakers, 5.4 h; measured) | Live-show hosts, pitch, pause check | CC BY 4.0 |

MUSAN is skipped: it is an 11.1 GB download (checked online), over the 5 GB limit, and optional.

Generated files go to `data/p03_bench/` (about 300 MB) and `data/p03_liveshow/` (about 40 MB). They contain ESC-50 audio, so they are never committed. Plots, text logs and label tracks are committed. Any committed audio uses no ESC-50 material and is listed in `NOTICE.md`.

**Splits, so nothing is tuned on test material.** Thresholds and the crowd classifier use the dev split only. FSDD: 2 dev speakers, 4 test speakers. Background noise: first half of each file for dev, second half for test. ESC-50: folds 1 to 3 for dev, 4 and 5 for test and the demo. LibriSpeech: separate speakers for fitting and for the demo.

### Benchmark format (P4 reads this)

```
data/p03_bench/v1/
  manifest.jsonl             one JSON object per clip
  noise/<split>/snr20/conv_000.wav
  noise/<split>/snr20/conv_000.labels.npy
  noise/<split>/snr20/conv_000.json
  crowd/<split>/snr20/...    same layout, with audience noise added
```

- `<split>` is `dev` or `test`. Folders are `snr20`, `snr10`, `snr05`, `snr00`. The same `conv_NNN` uses the same speech, gaps and noise excerpt at every SNR, so only the level changes.
- **WAV:** 16 kHz, mono, 16-bit PCM, 10 to 20 s.
- **Labels:** `int8` array of length `n_samples // 160`. Entry `i` covers samples `160*i` to `160*(i+1)`. 0 = background only, 1 = speech, 2 = crowd only. A frame is speech if at least half of it lies inside a speech segment. Speech wins over crowd.
- **Segment JSON and manifest row:**

| Key | Meaning |
|---|---|
| `clip_id`, `subset`, `split`, `seed`, `wav`, `labels` | Identity and relative paths |
| `sample_rate_hz`, `n_samples` | 16000 and length |
| `snr_target_db` | Requested SNR |
| `snr_true_db` | **Ground truth for P4.** Measured after mixing: speech power over speech samples only, divided by background power over the whole clip |
| `snr_total_db` | Same, with crowd overlapping speech counted as noise |
| `speech_rms_dbfs`, `noise_rms_dbfs`, `peak_scale` | Levels as written; `peak_scale` is one gain applied to the whole mix |
| `noise_file`, `noise_start_sample` | Where the background came from |
| `segments` | List of `{start_sample, end_sample, kind, source, speaker, digit}`; `kind` is `speech` or `crowd`; speaker and digit are null for crowd |

Three warnings for P4. SNR is over speech-active samples, not the whole file. FSDD clips carry their own recording noise, so the real ceiling is finite. For a clean SNR target, use the `noise` subset; `crowd` has bursts.

## e. Packages

**Nothing to install.** Already present: numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2, librosa 1.0.0, scikit-learn 1.9.1, soundfile 0.14.0, webrtcvad-wheels 2.0.14.post1, silero-vad 6.2.3, torch 2.15.0+cpu, pytest 9.2.0. `requirements-extra.txt` stays empty.

`sounddevice` is installed but does not import: the PortAudio system library is missing. P1 hit the same gap and used `arecord` and `aplay`. I do the same. The microphone loop reads raw PCM from an `arecord` pipe in 20 ms chunks.

## f. Tests

| Criterion | Test | Risk |
|---|---|---|
| [V] SNR within 0.1 dB, every file | `test_bench.py`: rebuilds stems from the seed and measures every written WAV | Low |
| [V] Streaming equals offline | `test_streaming.py`: random chunk sizes, all SNRs, two separate code paths | Low |
| [E] Under 1 ms per 20 ms chunk, RTF under 0.05 | `test_speed.py`: median and 99th percentile | Low; the machine is shared, so the test asserts on the median and prints p99 |
| Table of F1, FAR, miss for three systems at four SNRs | `test_report.py`: every cell present and equal to the saved JSON | Low |
| [E] Within about 0.05 F1 of WebRTC at 20 dB | `test_compare.py` | **May xfail** |
| Degradation at 0 to 5 dB explained | `test_stats.py`: Gaussian overlap grows as SNR falls; prose in `REPORT.md` | Low |
| Endpoint curve and justified hangover | `test_endpoint.py`: longer hangover never raises cut-offs | Low |
| [E] Synthetic pitch: median error under 1%, gross under 2% | `test_pitch.py` | Low |
| [E] LibriSpeech gross error under 10% vs `pyin` | `test_pitch.py`, on 5 utterances with cached `pyin` output | **May xfail** |
| [V] 440 Hz reads A4 within 1 cent | `test_tuner.py` | Low |
| Brief: Audacity label track | `test_cuts.py`: format, order, no overlaps, round trip | Low |
| Brief: speech wrongly cut and dead air found | `test_cuts.py`: scoring checked on a hand-made example | Low |

Also: step-signal unit tests for the state machine, FFT autocorrelation against `np.correlate`, ROC against scikit-learn, determinism of a rebuilt clip, and one test per fault.

The brief sets no pass mark for the customer numbers, so I report them as they come. Tests that need `./data` skip with a clear message when it is missing, since the repo is public.

## g. The demo, step by step

About 5 minutes with playback. `--no-pause --no-play` prints everything at once. The mix is built once and cached.

| Time | The user sees | The user hears |
|---|---|---|
| 0:00 | The customer's problem, and a 10-minute timeline: hosts, dead air, claps, laughs | 20 s of the raw show |
| 1:00 | Level over time with the tracked noise floor and both thresholds | Nothing |
| 1:30 | Events printing as audio streams in 20 ms chunks, with time per chunk | One question and answer from the show |
| 2:15 | Clapping passes the energy test; the crowd score catches it. One laugh it gets wrong | One clap, one laugh |
| 3:00 | The cut list and the path of the Audacity file | Nothing |
| 3:20 | Before and after timelines | The same 20 s, then the edited version |
| 4:15 | Final table for ours, WebRTC and Silero: minutes removed, speech wrongly cut (ms per minute), dead air found, crowd found | Nothing |
| 4:45 | The phone-agent view: same detector, different hangover, and why | Nothing |

`--full` plays the whole show before and after. The printout says the mix is synthetic.

**Ground truth in the mix.** LibriSpeech readers pause inside sentences. Speech is therefore marked from the clean voice track before mixing, so a pause inside a sentence is not counted as a lost word. All three systems go through the same cutter with the same padding.

## h. Deck outline

`tours/p03.html`, about 22 slides, built on `deck.css` and `deck.js`.

| # | Slide | Widget | Real numbers shown |
|---|---|---|---|
| 1 | Title: the editor's problem | | Minutes removed, speech wrongly cut |
| 2 | Watch it run | | Demo output |
| 3 | Where P3 sits in the voice loop | | |
| 4 | One detector, two costs | | Agent and editor settings |
| 5 | Loudness in frames | Drag frame size over a waveform | Levels from one clip |
| 6 | Zero crossings | Tone, hiss and vowel switch | ZCR by class |
| 7 | What SNR means | SNR slider with audio | Measured vs target SNR |
| 8 | Building a test set with known answers | | Clip counts, SNR error |
| 9 | Two overlapping hills | SNR slider moves the histograms | Overlap per SNR |
| 10 | The best threshold | Threshold and prior sliders | Bayes threshold and error |
| 11 | A floor that moves | Percentile and window sliders | Fixed vs adaptive result |
| 12 | Hysteresis and hangover | State machine stepper | Event counts with each fault |
| 13 | Streaming equals offline | | Test result, time per chunk |
| 14 | Head to head | Toggle systems and SNR | Full F1, FAR, miss table |
| 15 | ROC curves | Move the operating point | ROC points |
| 16 | Choosing the hangover | Hangover slider | Cut-offs vs added delay |
| 17 | Crowd noise | Feature scatter | Clap and laugh accuracy |
| 18 | The cut list | Before and after timeline | Customer table |
| 19 | Pitch: autocorrelation to YIN | Lag slider, octave error | Pitch error table |
| 20 | Break it | | Real output per fault |
| 21 | Code map, numbers to know, defend it | Reveal questions | Our own numbers |
| 22 | Quick check | Quiz, 7 questions | |

Deck audio uses LibriSpeech and Speech Commands only, with credit. No ESC-50 audio goes in the deck; the crowd is heard in the demo. The 15 to 25 hours figure is labelled as an unsourced claim, and the $300 to $600 figure is not used.

## i. Compute

Measured today: WebRTC 1.4 us per frame, Silero 348 us per 32 ms chunk (JIT, one thread), `librosa.pyin` 3.3 s per second of audio.

| Command | Estimated time |
|---|---|
| `bench` (560 clips, about 2.3 h of audio) | 1 min |
| `compare`, Silero over the full benchmark | 90 s in one process, about 30 s over 4 |
| `compare`, everything else, from cached features | Under 1 min |
| `endpoint` | Under 1 min |
| `pitch` on LibriSpeech | About 1 min: `pyin` on 5 utterances side by side, then cached |
| `liveshow` and `demo` without playback | Under 1 min |
| Full test suite | 1 to 2 min |

Slow work is split into independent parts that run side by side: Silero by clip, `pyin` by utterance, tests by file. Every part stays on cores 0 to 7, with at most 4 worker processes at one thread each. That leaves room for the other workers, and I still start only one heavy job at a time. Speed measurements run alone, because parallel load would spoil them.

Nothing in the spec needs a GPU.

## j. Risks and open questions

**Risks**

1. **Laughter may be cut or kept wrongly.** Settings favour keeping audio. Results are reported separately for claps and laughs.
2. **Loud crowd hurts the energy VAD.** The `crowd` subset is reported apart from `noise`, so the spec's comparison stays clean.
3. **Digits are not conversation.** FSDD gives exact labels but only ten words. The LibriSpeech check partly covers this.
4. **Premature cut-offs depend on what counts as a pause.** Benchmark gaps are random, so I treat gaps under 1.0 s as mid-turn pauses (`--turn-gap-s`). As a second view, any endpoint inside a LibriSpeech sentence counts as premature.
5. **One noise file is a person miaowing.** It stays labelled as non-speech and gets its own line in the failure analysis.
6. **Only six background noise files.** Dev and test use different parts of the same recordings, so results may flatter all systems.
7. **Silero looks at 32 ms at a time.** Its decisions are spread onto the 10 ms grid; the report says how.

**Questions**

1. **The owner's recordings.** The spec wants 2 minutes in three places, hand-labelled. Default: I build `record` and `check-own`, mark that check as not run, and the owner adds recordings later. OK?
2. **Audacity is not installed here.** Default: I test the label file against the documented format and say it was not opened in Audacity. OK?
3. **PortAudio.** Default: use `arecord` in place of the spec's `sounddevice`, with no system install. OK?
4. **Benchmark location.** Is `data/p03_bench/v1/` right for P4, and does the format above cover what it needs?

## k. Build order

1. **M1 Benchmark:** `sources`, `mixing`, `bench`, `listen`. Done when the SNR test passes on every file.
2. **M2 Statistics:** features, histograms, Gaussian fits, Bayes threshold.
3. **M3 Streaming VAD:** floor, state machine, events, faults. Done when streaming equals offline.
4. **M4 Head-to-head:** adapters, metrics, tables, ROC. Tune on dev, then run test once.
5. **M5 Endpointing:** hangover sweep and operating point.
6. **M6 Customer add-on:** crowd classifier, live show, cutter, label export, scoring.
7. **M7 Pitch:** autocorrelation, YIN, evaluation, tuner.
8. **M8 Demo and report:** `demo`, `live`, `REPORT.md`, captured outputs, README and `NOTICE.md`.
9. **M9 Deck.** Then push, open the PR and send the finish report.

Pitch comes after the customer work because the spec calls it the first thing to cut.
