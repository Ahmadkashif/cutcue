# Cutcue

Finds the dead air and crowd noise in a live-show recording and hands the editor a cut list.

P3 of a 20-build voice AI portfolio: **Endpointer**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Live-event podcast producers and their audio editors.

**The problem, in their words** (paraphrased from research notes): "A 90-minute live show takes 15-25 hours to edit because of dead air and crowd noise." The hours are an unsourced claim. Nothing here measures editing time.

**Status:** Built. Tested on synthetic shows mixed from public recordings, not on a real podcast.

## Results

| System | Minutes removed, of 10 | Speech wrongly cut | Dead air found | Clapping found | Laughing found |
|---|---|---|---|---|---|
| ours | 1.40 | 33 ms per min | 79% | 76% | 3% |
| ours, no crowd step | 1.02 | 30 ms per min | 76% | 3% | 2% |
| WebRTC mode 3 | 1.03 | 10 ms per min | 76% | 5% | 3% |
| Silero | 1.50 | 3 ms per min | 78% | 67% | 38% |
| Silero + our crowd step | 1.57 | 4 ms per min | 78% | 81% | 38% |

Silero, a small neural detector, is the better cutter: it removes a little more and cuts less speech. Ours needs no model and can be read line by line.

Mean of five synthetic 10-minute test shows. Every system's settings were chosen the same way on four other shows. All numbers, including the weak ones, are in `p03_endpointer/REPORT.md`.

## Run it

From this folder:

```
./vl -m p03_endpointer demo                                      # eight steps, with sound
./vl -m p03_endpointer cut --input show.wav --export-cuts cuts.txt   # an Audacity label track
./vl -m p03_endpointer all                                       # every number in the report
./vl -m pytest p03_endpointer -q
```

Choosing the settings again is the slow part. The full `tune` took 432 s here, with 4 processes on a busy shared machine. To run less of it, pick parts. The others keep their saved settings:

```
./vl -m p03_endpointer tune --only agent                 # phone-agent settings, 7 s
./vl -m p03_endpointer tune --only baselines             # WebRTC and Silero settings, 2 s
./vl -m p03_endpointer tune --only cutter --workers 2    # the editor's settings, with 2 processes
```

The first run of `bench` builds the benchmark in `./data` from datasets that are already there: LibriSpeech dev-clean, FSDD, Speech Commands background noise and ESC-50. Tests that need it are skipped with a reason when it is missing.

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## What is inside

- `vad/`: a voice activity detector from energy and zero crossings, live and offline, plus the benchmark and scoring.
- `crowd/`: a small statistical model that tells clapping from speech. It misses most laughter.
- `cut/`: from detections to a cut list, an Audacity label track and an edited file.
- `pitch/`: autocorrelation and YIN from scratch, and a tuner.

## Using the benchmark elsewhere

```python
from p03_endpointer.vad.bench import load_manifest
rows = load_manifest(subset="noise", split="test")   # dicts with absolute wav and label paths
```

Labels are one `int8` per 10 ms: 0 background, 1 speech, 2 crowd only. **The `noise` subset is the clean SNR target.** In the `crowd` subset the clapping and laughing come on top of the stated SNR. Tune on `split="dev"` and score on `split="test"`: they share no speaker and no crowd clip.

## Not done

- The check on the owner's own hand-labelled recordings is **not run**. `record` and `check-own` are ready. Recordings stay in `./data` and are never committed.
- The label track is tested against the documented format. It has not been opened in Audacity.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- `PLAN.md`: the plan this was built to. Changes since: `tune` and `faults` commands, separate phone-agent settings, continuous speech added to the tuning set, a flat-window autocorrelation, and five test shows instead of one.
- Deck: `../../study-track/tours/p03.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.

## Contributing

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.
