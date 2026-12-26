"""Interpret explicit .cube header declarations, never a file name or table shape.

The format has no universal color-space tag. Unknown means unverified, not
Rec.709. The only LUT slot currently available runs after input normalization.
"""
import re


class LUTDomainError(ValueError):
    """A conversion cannot be used as a creative look."""


LOOK_REQUIRED = ('This LUT is a color conversion. Choose a Rec.709 to Rec.709 creative LUT '
                 'and keep the original source input setting.')
LOOK_NOTICE = ('LUT input or output is unverified. Confirm Rec.709 to Rec.709 with the '
               'provider. Do not use a camera conversion here.')

_SIDE = r'input|output|输入|输出'
_LABEL = (r'(?:[ -]*(?:colou?r[ -]*space|encoding|gamma|gamut|curve|'
          r'transfer(?:[ -]*(?:function|curve))?|色彩空间))? *[:=：] *')
_FIELD = re.compile(rf'({_SIDE}){_LABEL}', re.I)
_NEXT_FIELD = re.compile(rf'(?:[.;,|。；] *| )(?=(?:{_SIDE}){_LABEL})', re.I)
_SDR = re.compile(r'(?:rec|bt)[. -]?709(?: ?\(sdr\)| sdr| gamma 2\.[24])?', re.I)
_OTHER = re.compile(
    r'(?:(?:arri|canon|fujifilm|panasonic|sony|dji|nikon|iphone) )?'
    r'(?:apple[ -]?log(?:[ -]?[12])?|[scdfvn][ -]?log(?:[ -]?(?:[123]c?|m))?|'
    r'log[ -]?c[34]?|log(?: ?[123])?|(?:bmd|blackmagic(?: design)?) film(?: gen ?[45])?|'
    r'v-709|aces(?:cct|cc|cg)?|linear(?: (?:rec|bt)[. -]?709)?|srgb|hdr(?:10)?|hlg|pq|'
    r'st[ .-]?2084|(?:rec|bt)[. -]?(?:2020|2100)|(?:(?:display|dci)[ -]?)?p3|'
    r'(?:s|f)[ -]?gamut(?:3(?:\.cine)?|c)?|arri wide gamut [34]|(?:rec|bt)[. -]?709 ?\(?linear\)?)'
    r'(?: (?:[sf][ -]?gamut(?:3(?:\.cine)?|c)?|bt\.?2020|rec\.?2020|wide gamut [34]))?'
    r'(?: ?\([^()]*\))?', re.I)
_SEPARATOR = re.compile(r'(?:->|→|=>|\bto\b)', re.I)


def _domain(value, *, field=False):
    value = value.strip(' \t.;。"\'')
    if _SDR.fullmatch(value):
        return 'rec709'
    parts = [part.strip() for part in re.split(r'[/,]', value)]
    # An unlabelled mapping must consist entirely of profile names. Prose
    # like "use after converting Apple Log / V-Log to Rec.709" is guidance.
    if any(_OTHER.fullmatch(part) for part in parts) and (
            field or all(_OTHER.fullmatch(part) or _SDR.fullmatch(part) for part in parts)):
        return 'other'
    return 'unknown'


class CubeHeader:
    """Read only pre-table, named fields and explicit source → output pairs."""
    def __init__(self):
        self.inputs = set()
        self.outputs = set()

    def add(self, text, *, title=False):
        # Ordinary comments are ignored. Never search prose for camera names.
        text = ' '.join(text.replace('_', ' ').split())
        if not text:
            return
        text = re.sub(r'\b(rec|bt)\. (?=\d)', r'\1.', text, flags=re.I)
        if not title and _FIELD.match(text):
            for field in re.split(_NEXT_FIELD, text):
                match = _FIELD.match(field)
                if not match:
                    continue
                value = re.split(r'\. |[;。；]', field[match.end():], maxsplit=1)[0]
                if not self._mapping(value):
                    side = self.inputs if match[1].lower() in ('input', '输入') else self.outputs
                    side.add(_domain(value, field=True))
            return
        if title and text.endswith(')'):
            # e.g. TITLE "Name (Apple Log to Rec.709)"
            suffix = text.rsplit('(', 1)[-1][:-1]
            if self._mapping(suffix):
                return
        self._mapping(text)

    def _mapping(self, text):
        parts = _SEPARATOR.split(text, maxsplit=1)
        if len(parts) == 2:
            left = _domain(parts[0])
            right = _domain(re.sub(r' reference$', '', parts[1].strip(), flags=re.I))
            if 'unknown' not in (left, right):
                self.inputs.add(left)
                self.outputs.add(right)
                return True
        return False

    def result(self):
        if 'other' in self.inputs or 'other' in self.outputs:
            return 'incompatible'
        if self.inputs == self.outputs == {'rec709'}:
            return 'rec709'
        return 'unknown'


def active_layer_lut(layer) -> bool:
    """Check the layer and grade switches without opening any file."""
    grade = layer.grade
    return bool(layer.enabled and grade is not None and grade.enabled
                and grade.lut_path and grade.lut_strength > 0)
