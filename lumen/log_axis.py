"""Apply a proven QuickTime quarter-turn only after decoding 4:2:2 to RGB16."""
from __future__ import annotations

import re

_ERROR = 'Unsupported Apple Log display matrix.'
_FILTER = {90: 'transpose@cutcat_log=cclock', 270: 'transpose@cutcat_log=clock'}


def quarter_turn(item, *, frame=False):
    """Accept only a pure quarter-turn or absent side data, never a rounded angle."""
    side = item.get('side_data_list', [])
    if 'rotate' in item.get('tags', {}):
        raise ValueError(_ERROR)
    if side == []:
        return 0
    if not isinstance(side, list) or len(side) != 1 or not isinstance(side[0], dict):
        raise ValueError(_ERROR)
    entry = side[0]
    angle = entry.get('rotation')
    text = entry.get('displaymatrix')
    if (entry.get('side_data_type') != ('3x3 displaymatrix' if frame else 'Display Matrix')
            or type(angle) is not int or angle not in (90, -90)
            or not isinstance(text, str) or len(text) > 512):
        raise ValueError(_ERROR)
    rows = text.strip().splitlines()
    if len(rows) != 3:
        raise ValueError(_ERROR)
    values = []
    for i, row in enumerate(rows):
        match = re.fullmatch(f'{i:08d}:' + r'\s+(-?[0-9]+)\s+(-?[0-9]+)\s+(-?[0-9]+)\s*', row)
        if not match:
            raise ValueError(_ERROR)
        values.extend(map(int, match.groups()))
    # Matrix rows use 16.16 for the axes, 2.30 for the last column.
    unit = 65536 if angle == 90 else -65536
    if values != [0, -unit, 0, unit, 0, 0, 0, 0, 1 << 30]:
        raise ValueError(_ERROR)
    return angle % 360


def rgb_permutation(turn):
    if not turn:
        return []
    if turn not in _FILTER:
        raise ValueError(_ERROR)
    return [_FILTER[turn]]


def decoder_options(filters):
    """The named planar RGB permutation owns rotation for this video input."""
    return ['-noautorotate'] if any(f in _FILTER.values() for f in filters) else []
