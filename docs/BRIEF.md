# Customer brief: P3 Endpointer (Cutcue)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Fits the spec

**Customer:** Live-event podcast producers and their audio editors

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "A 90-minute live show takes 15-25 hours to edit because of dead air and crowd noise."

**Evidence:** Unsourced (model-written). Research vault entry `niches/podcasting-networks/live-event-podcast-producers/fix.md`.

## What changes in the build

- In the benchmark builder, add audience noise (ESC-50 clapping and laughing) as a non-speech class next to background noise.
- Add `--export-cuts`: write the dead-air and crowd-only spans as an Audacity label track (tab-separated start, end, label) that an editor can import.

## The demo you show

Run it on a 10-minute synthetic live-show mix, play the before and after with dead air cut, then print the minutes removed and the speech cut by mistake.

## The number that answers the pain

Speech wrongly cut (ms per minute) and the share of labelled dead air found, against WebRTC VAD and Silero.

## Interview line

> An endpointer for a phone agent and a dead-air cutter for an editor are the same detector with different costs: the agent hates a late cut-off, the editor hates a lost word.

## Limits and guardrails

- The 15-25 hours and the $300-600 per episode are unsourced vault claims.
- ESC-50 carries a non-commercial licence, so it is fine for a demo but not for a product.
