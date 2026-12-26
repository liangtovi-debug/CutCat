"""Progressive highlight on a complete, stable caption layout.

The source supplies a cue interval, not speech alignment. Assign its words
integer project-frame starts. Automatic line breaks cannot change those
starts. Keep each grapheme intact, and bound graph growth on long captions.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import math
import unicodedata

import regex

MAX_STEPS = 20


def boundaries(text: str, duration: int) -> tuple[tuple[int, int], ...]:
    """(local start, exclusive source cut) for each cumulative highlight."""
    cuts = []
    word = False
    for m in regex.finditer(r'\X', text):
        cluster = m.group()
        if cluster.isspace():
            word = False
            continue
        wide = any(unicodedata.east_asian_width(c) in ('W', 'F') for c in cluster)
        if wide or not word:
            cuts.append(m.end())
        else:
            cuts[-1] = m.end()
        word = not wide
    count = min(duration, len(cuts), MAX_STEPS)
    return tuple((i * duration // count, cuts[round((i + 1) * len(cuts) / count) - 1])
                 for i in range(count))


@dataclass(frozen=True)
class Run:
    text: str
    x: int
    baseline: int
    start: int


@dataclass(frozen=True)
class Plan:
    width: int
    height: int
    runs: tuple[Run, ...]
    starts: tuple[int, ...]

    def step(self, local):
        return self.starts[bisect_right(self.starts, local) - 1]


def plan(cue, layout, font, check=None):
    """Position once on the full block. Only each run's fill may change.

    layout_caption only inserts LF. Index cuts ignoring LF, so that inserted
    breaks, manual blank lines and repeated words do not need string search.
    Tabs reserve four spaces, as in the layout measurement.
    """
    steps = boundaries(cue.text, cue.duration)
    if not steps:
        raise ValueError('Cannot highlight a blank caption.')
    cuts = [end - cue.text.count('\n', 0, end) for _, end in steps]
    advance = font.font.height + layout.line_spacing
    lines = layout.lines
    width = 0
    runs = []
    pos = 0
    for row, line in enumerate(lines):
        if check:
            check()
        width = max(width, math.ceil(font.getlength(line.replace('\t', '    '))))
        left = 0
        for (start, _), cut in zip(steps, cuts):
            right = min(len(line), cut - pos)
            if right <= left:
                continue
            # Strip only entire whitespace clusters. A space carrying a
            # combining mark must keep its base.
            ink = [m for m in regex.finditer(r'\X', line[left:right]) if not m.group().isspace()]
            if ink:
                text_start = left + ink[0].start()
                part = line[text_start:left + ink[-1].end()]
                offset = round(font.getlength(line[:text_start].replace('\t', '    ')))
                runs.append(Run(part.replace('\t', '    '), offset, row * advance, start))
            left = right
            if left == len(line):
                break
        pos += len(line)
    # Measure ink relative to a common baseline, allowing explicit empty
    # first/last lines to retain their vertical space.
    top = min([0] + [s.baseline + font.getbbox(s.text, anchor='ls')[1] for s in runs])
    bottom = max([(len(lines) - 1) * advance] +
                 [s.baseline + font.getbbox(s.text, anchor='ls')[3] for s in runs])
    return Plan(width, max(1, bottom - top),
                tuple(Run(s.text, s.x, s.baseline - top, s.start) for s in runs),
                tuple(start for start, _ in steps))
