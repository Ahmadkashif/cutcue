# Cutcue

Finds the dead air and crowd noise in a live-show recording and hands the editor a cut list.

P3 of the voice AI study track: **Endpointer**. Private repo.

**Customer:** Live-event podcast producers and their audio editors.

**Their pain:** "A 90-minute live show takes 15-25 hours to edit because of dead air and crowd noise."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p03_endpointer demo
./vl -m pytest p03_endpointer -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p03.html`
- `CLAUDE.md`: the rules the building agent follows.
