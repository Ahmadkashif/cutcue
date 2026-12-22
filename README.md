# Cutcue

Finds the dead air and crowd noise in a live-show recording and hands the editor a cut list.

P3 of a 20-build voice AI portfolio: **Endpointer**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** Live-event podcast producers and their audio editors.

**The problem, in their words** (paraphrased from research notes): "A 90-minute live show takes 15-25 hours to edit because of dead air and crowd noise."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p03_endpointer demo
./vl -m pytest p03_endpointer -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p03.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
