# Cutcue: P3 Endpointer

Finds the dead air and crowd noise in a live-show recording and hands the editor a cut list.

You are the agent building P3 of the owner's voice AI study track, a 20-build public portfolio. Up to four agents build four projects at the same time, each in its own folder under `learning/projects/`. Status: Not started.

## Read first, in this order

1. `docs/BRIEF.md`: the customer, what changes in the build, the demo, the number to measure, and what must not be claimed. Where the brief and the spec differ, the brief wins.
2. `docs/SPEC.md`: the roadmap spec (goal, concepts, deliverables, milestones, acceptance criteria, interview questions).
3. `../../study-track/TOUR_SPEC.md`: the header notes and sections 3 and 4 (build rules). Section 5, the long text tour, is superseded by the deck format. Where TOUR_SPEC says code lives in `voicelab/`, it now lives here.
4. The reference build: `../p01-toneline/p01_phoneline` (code) and `../../study-track/tours/p01.html` (deck).

## What ships

- The build, as the Python package `p03_endpointer/` in this folder, with a one-command live demo: `./vl -m p03_endpointer demo`. Where there is audio, the demo plays it through aplay.
- Tests in `p03_endpointer/tests/` that pass (`./vl -m pytest p03_endpointer -q`). If a spec threshold isn't met, mark the test xfail with an honest reason.
- Real stdout from every run the deck shows, saved in `p03_endpointer/outputs/*.txt`, plus the plots.
- A short visual deck at `../../study-track/tours/p03.html`, built like p01.html on `assets/deck.css` and `assets/deck.js`, with its images and audio in `../../study-track/assets/p03/`. It has live canvas widgets, real measured numbers, audio from the build, reveal questions and a quiz, and it tells the customer story from the brief.

## Rules

- You write the code. The owner runs the demo, studies the code through the deck, and changes behaviour through CLI flags, so every knob is a flag.
- Every module gets a docstring. Mark the code a deck stop covers with `# [S#] label`. Keep functions short, name constants with units, and fix seeds.
- Never fake a number. Every figure in the deck comes from a real run. Label estimates as estimates.
- CPU only (16 cores, 31 GB RAM, no GPU). Run Python only through `./vl`, which uses the shared environment, pins work to cores 0-7 at nice 10 and caps threads at 8. All four agents share those 8 cores, so keep a single command under about 3 minutes and a training run under about 20. If the spec needs a GPU, build the full script, run a scaled-down CPU version, and cite the published full-scale numbers as not reproduced here.
- Shared environment: `../../voicelab/.venv` (Python 3.12, CPU torch). Never upgrade or downgrade a package that is already installed; another agent depends on it. If you need a version that conflicts, stop and ask the owner. Install extras one at a time with `uv pip install --python ../../voicelab/.venv/bin/python <pkg>==<version>` and pin them in this folder's `requirements-extra.txt`.
- Data: `./data` links to the shared `../../voicelab/data` (FSDD, LibriSpeech dev-clean, librispeech_lm, Speech Commands v0.02, ESC-50, text). Put new downloads there, under about 5 GB for this project, and say what you downloaded in the deck. Data and models are never committed.
- Earlier builds import as packages, for example `from p01_phoneline.stft import stft`: every project folder is on the shared environment's path. Code this build imports from earlier builds: P1 (toneline). Earlier builds it learns from: P2 (burnprint). If one isn't built yet, use the library equivalent and say in the deck which project builds the from-scratch version.
- Stay in this folder, plus your own deck and assets paths in `../../study-track/`. Don't edit other projects, `learning/voicelab/`, the study-track home page, the roadmap or TOUR_SPEC.
- No outreach to any company named in the brief. No real patient, customer or child data. Use the owner's own voice only, with consent. Place test calls and run attacks only against your own local stack.
- This repo is public under the MIT licence. Never commit secrets, API keys, phone numbers or personal data; keep keys in an untracked `.env`. Commit no audio derived from a non-commercial dataset (ESC-50 is CC BY-NC). For any other dataset-derived file you commit, add its source and licence to `NOTICE.md`.
- Prose in the deck and README: plain English, short sentences, no em-dashes, no "leverage", "robust" or "seamless".

## Git

Commits and pull requests follow `~/Desktop/code/GITHUB-WORKFLOW.md`. Read it before any git or GitHub command.

- This folder is the public repo `Ahmadkashif/cutcue`.
- This project is built by a squad, so its orchestrator does all git work. The builder never branches, commits, pushes, or opens or merges a PR. When a piece of work is ready, the builder tells the orchestrator which paths changed and how they were tested.
- Every commit message ends with a `Co-Authored-By: Claude` trailer (with the exact model name where known).

## When you finish

Report in under 250 words: files created, test results, the slowest command's runtime, extra packages and downloads, anything in the spec you couldn't do on CPU and what you did instead, and the paths you changed. Then stop and wait for the orchestrator.
