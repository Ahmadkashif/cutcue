"""Read and write Audacity label tracks.

What it is: a plain text file, one label per line: start, end and text,
separated by tabs, times in seconds. Import it in Audacity with
File > Import > Labels.

Why it exists in a voice agent: an editor will not trust a tool that cuts for
them. A label track shows every proposed cut on their own timeline first.
Format: https://manual.audacityteam.org/man/importing_and_exporting_labels.html
"""
from __future__ import annotations

from pathlib import Path

from p03_endpointer.cut.cutter import Cut


def format_labels(cuts: list[Cut]) -> str:
    return "".join(f"{c.start_s:.6f}\t{c.end_s:.6f}\t{c.label}\n" for c in cuts)


def write_labels(path: str | Path, cuts: list[Cut]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(format_labels(cuts))
    return path


def read_labels(path: str | Path) -> list[Cut]:
    """Lines that start with a backslash hold frequency ranges in newer files; skip them."""
    cuts = []
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.startswith("\\"):
            start, end, *text = line.split("\t")
            cuts.append(Cut(float(start), float(end), text[0] if text else ""))
    return cuts
