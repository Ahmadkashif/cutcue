# Third-party material

The code and docs in this repo are MIT-licensed (see `LICENSE`).

No audio is committed. Datasets sit in `./data`, which git ignores.

These committed files hold numbers or pictures derived from datasets:

| Files | Derived from | Licence of the source |
|---|---|---|
| `p03_endpointer/outputs/results/*.json`, `outputs/*.txt`, `outputs/tuned*.json`, plots, `REPORT.md` | All four datasets below | Scores, settings and charts only |
| `p03_endpointer/outputs/crowd_model.json` | LibriSpeech and ESC-50 | 5 means and a 5 x 5 covariance matrix per class. No audio can be recovered from it. |

| Dataset | Used for | Licence | Source |
|---|---|---|---|
| LibriSpeech dev-clean | Hosts in the live show, sentences for endpointing and pitch | CC BY 4.0 | <https://www.openslr.org/12> |
| Free Spoken Digit Dataset | Speech in the benchmark | CC BY-SA 4.0 | <https://github.com/Jakobovski/free-spoken-digit-dataset> |
| Speech Commands v0.02, `_background_noise_` | Background noise | CC BY 4.0 | <https://arxiv.org/abs/1804.03209> |
| ESC-50, clapping and laughing | Crowd noise | CC BY-NC 3.0 | <https://github.com/karolpiczak/ESC-50> |

ESC-50 is for non-commercial use. No ESC-50 audio, and no audio mixed from it, is in this repo or in the deck. `crowd_model.json` was fitted on it, so fit the model on other recordings before any commercial use.

## Telemetry in onnxruntime

The shared environment has onnxruntime 1.31.1, which includes a client for Microsoft's telemetry collector and keeps a device ID and an event queue in `~/.cache/Microsoft/DeveloperTools/.onnxruntime/`. `./vl` sets `ORT_DISABLE_TELEMETRY=1`, so any run here that loads onnxruntime, directly or through another library, leaves it off. In a test with a fresh cache folder, that setting stopped it writing either file. Runs made before 24 December 2026 did not have it set.
