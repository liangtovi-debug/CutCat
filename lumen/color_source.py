"""Strict source color metadata interpretation, shared by import and render.

Unknown tags are stated assumptions, never camera-gamut or HDR transforms.
Transfer equations live in color.py; YUV matrix/range decoding uses libzimg.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

UNKNOWN_TAGS = ("unknown", "unspecified", "reserved")
APPLE_LOG_ENCODING = "apple_log_bt2020"
INPUT_ENCODINGS = ("rec709", "srgb", "linear_rec709", APPLE_LOG_ENCODING)
INPUT_LABELS = {"rec709": "Rec.709", "srgb": "sRGB", "linear_rec709": "Linear Rec.709", APPLE_LOG_ENCODING: "Apple Log 1 / BT.2020 (experimental)"}
TRANSFER_ENCODINGS = {
    "bt709": "rec709",
    "iec61966-2-1": "srgb",
    "linear": "linear_rec709",
    # Mainstream HDR / Wide-gamut / Broadcast / Camera transfers automatically normalized to Rec.709 at decode:
    "arib-std-b67": "rec709",
    "smpte2084": "rec709",
    "bt2020-10": "rec709",
    "bt2020-12": "rec709",
    "smpte170m": "rec709",
    "bt470bg": "rec709",
    "bt470m": "rec709",
    "smpte240m": "rec709",
    "iec61966-2-4": "rec709",
    "log100": "rec709",
    "log316": "rec709",
    "gamma22": "rec709",
    "gamma28": "rec709",
}
HDR_TRANSFERS = {"arib-std-b67": "HLG", "smpte2084": "PQ"}
HDR_SDR_STATUS = ("{transfer} HDR is tone-mapped to SDR Rec.709 for preview and standard export. "
                  "Use a separate HDR export for compatible cuts.")
_RGB16_FORMATS = frozenset(("rgb48le", "rgb48be", "gbrp16le", "gbrp16be"))
TRANSFER_ZSCALE = {
    "bt709": "709",
    "iec61966-2-1": "709",
    "linear": "709",
    "arib-std-b67": "arib-std-b67",
    "smpte2084": "smpte2084",
    "bt2020-10": "2020_10",
    "bt2020-12": "2020_12",
    "smpte170m": "601",
    "bt470bg": "bt470bg",
    "bt470m": "bt470m",
    "smpte240m": "smpte240m",
    "iec61966-2-4": "709",
    "log100": "709",
    "log316": "709",
    "gamma22": "bt470m",
    "gamma28": "bt470bg",
}
MATRICES = {
    "bt709": "709",
    "bt470bg": "470bg",
    "smpte170m": "170m",
    "bt2020nc": "2020_ncl",
    "bt2020c": "2020_cl",
    "fcc": "fcc",
    "smpte240m": "smpte240m",
    "ycgco": "ycgco",
    "chroma-derived-nc": "2020_ncl",
}
PRIMARIES_ZSCALE = {
    "bt709": "709",
    "bt2020": "2020",
    "smpte432": "smpte432",
    "smpte431": "smpte431",
    "smpte170m": "170m",
    "bt470bg": "bt470bg",
    "bt470m": "bt470m",
    "film": "film",
    "smpte240m": "smpte240m",
}


def matching_input_encoding(transfer):
    """Known, supported source transfer assignment, or None if untagged."""
    if transfer in UNKNOWN_TAGS:
        return None
    if not isinstance(transfer, str) or transfer not in TRANSFER_ENCODINGS:
        raise ValueError(f"Only SDR Rec.709-primary inputs are supported; color_transfer={transfer}. "
                         "Convert unsupported Log/HDR to SDR Rec.709 before importing.")
    return TRANSFER_ENCODINGS[transfer]


def _tag(stream, name):
    value = stream.get(name, "unknown")
    if not isinstance(value, str) or not value or any(ord(c) < 32 for c in value):
        raise ValueError(f"Malformed source {name} metadata")
    return value


@dataclass(frozen=True)
class SourceColor:
    pixel_format: str
    color_space: str
    color_transfer: str
    color_primaries: str
    color_range: str
    is_rgb: bool
    matrix: str
    range: str
    input_encoding: str = "rec709"
    needs_tonemap: bool = False
    primaries_zscale: str = "709"
    transfer_zscale: str = "709"
    log_turn: int = 0


def source_color_from_stream(stream, input_encoding="rec709"):
    """Validate a real video stream and resolve DaVinci-compatible color metadata."""
    if not isinstance(stream, dict):
        raise ValueError("Malformed video color metadata")
    pixel_format = _tag(stream, "pix_fmt")
    matrix, transfer, primaries, range_tag = (
        _tag(stream, key) for key in ("color_space", "color_transfer", "color_primaries", "color_range"))
    side_data = stream.get("side_data_list", [])
    if not isinstance(side_data, list) or any(not isinstance(item, dict) for item in side_data):
        raise ValueError("Malformed video side metadata")
    if input_encoding == APPLE_LOG_ENCODING:
        info = _apple_log_source(pixel_format, matrix, transfer, primaries, range_tag, side_data)
        if (stream.get('codec_name') == 'prores' and stream.get('codec_tag_string') in ('apcn', 'apch')
                and pixel_format == 'yuv422p10le'
                and any(s.get('side_data_type') == 'Display Matrix' for s in side_data)):
            from .log_axis import quarter_turn
            try:
                turn = quarter_turn(stream)
            except ValueError:
                # Preserve the existing non-stabilized decoder for other
                # matrices. Stabilization separately requires strict stream
                # and every-frame proof before accepting the source.
                return info
            return replace(info, log_turn=turn)
        return info
    if input_encoding not in INPUT_ENCODINGS:
        raise ValueError("Unsupported input encoding")
    matching_input_encoding(transfer)
    if primaries not in (*UNKNOWN_TAGS, *PRIMARIES_ZSCALE):
        raise ValueError(f"Unsupported source color_primaries={primaries}.")
    if matrix not in (*UNKNOWN_TAGS, "gbr", "rgb", *MATRICES):
        raise ValueError(f"Unsupported source color_space={matrix}.")
    if range_tag not in (*UNKNOWN_TAGS, "pc", "tv"):
        raise ValueError(f"Unsupported source color_range={range_tag}")
    is_rgb = pixel_format.startswith(("rgb", "bgr", "gbr", "argb", "abgr", "rgba", "bgra", "pal", "0rgb", "0bgr", "x2rgb", "x2bgr"))
    if not is_rgb and not pixel_format.startswith(("yuv", "yuva", "nv", "p0", "p2", "p4", "gray", "ya", "uyvy", "yuyv", "yvyu", "vuy", "xv", "ayuv", "qsv", "vaapi", "d3d11")):
        raise ValueError(f"Unsupported source pixel format: {pixel_format}")
    if not is_rgb and matrix in ("gbr", "rgb"):
        raise ValueError("YUV source has contradictory RGB matrix metadata")
    # The verified studio-swing decoder is planar RGB16, explicitly Rec.709.
    # Do not infer its coding from an absent matrix, transfer or primaries, or
    # apply the same code endpoints to alpha, linear light or other depths.
    if is_rgb and range_tag == "tv" and not (
            pixel_format == "gbrp16le" and matrix in ("gbr", "rgb")
            and transfer == primaries == "bt709" and not side_data):
        raise ValueError("Limited-range RGB input is unsupported. Convert to full-range RGB or correctly tagged SDR YUV before importing.")
    # RGB16 BT.2020 alone cannot distinguish linear, encoded or Log values.
    # Keep the explicit Log path above and ordinary wide-gamut YUV separate.
    if pixel_format in _RGB16_FORMATS and primaries == "bt2020" and transfer in UNKNOWN_TAGS:
        raise ValueError("BT.2020 RGB16 has no transfer tag. Verify the transfer before import. "
                         "Use Import Apple Log 1 only for confirmed Apple Log 1 footage.")
    source_range = ("full" if range_tag == "pc" else "limited" if range_tag == "tv"
                    else "full" if is_rgb or pixel_format.startswith("yuvj") else "limited")
    needs_tonemap = transfer in HDR_TRANSFERS
    default_primaries = "2020" if needs_tonemap else "709"
    primaries_z = PRIMARIES_ZSCALE.get(primaries, default_primaries)
    transfer_z = TRANSFER_ZSCALE.get(transfer, "709")
    default_matrix = "2020_ncl" if (primaries == "bt2020" or needs_tonemap) else "709"
    resolved_matrix = "gbr" if is_rgb else MATRICES.get(matrix, default_matrix)
    return SourceColor(
        pixel_format, matrix, transfer, primaries, range_tag, is_rgb,
        resolved_matrix, source_range, "rec709",
        needs_tonemap=needs_tonemap,
        primaries_zscale=primaries_z,
        transfer_zscale=transfer_z,
    )


def _apple_log_source(pixel_format, matrix, transfer, primaries, range_tag, side_data=()):
    """A deliberately narrow explicit profile, not camera/filename detection.

    The decoder must expose original Log code values. Unknown transfer is
    required: tagged SDR/PQ/HLG is a conflict, not permission to override it.
    Primaries, YUV matrix and code range may never be inferred for this path.
    """
    for item in side_data:
        name = str(item.get("side_data_type", "")).lower()
        if any(token in name for token in ("hdr", "mastering display", "content light", "dovi", "dolby", "2094")):
            raise ValueError("Experimental Apple Log 1 does not accept HDR side metadata.")
    if transfer not in UNKNOWN_TAGS or primaries != "bt2020":
        raise ValueError("Experimental Apple Log 1 requires unknown transfer and explicit BT.2020 primaries; conflicting SDR/HDR tags are not overridden.")
    yuv_formats = {"yuv420p10le", "yuv422p10le", "yuv444p10le"}
    if pixel_format in _RGB16_FORMATS:
        if range_tag != "pc" or matrix not in (*UNKNOWN_TAGS, "rgb", "gbr"):
            raise ValueError("Experimental Apple Log RGB requires full-range RGB16 and RGB matrix metadata.")
        return SourceColor(pixel_format, matrix, transfer, primaries, range_tag,
                           True, "gbr", "full", APPLE_LOG_ENCODING)
    if pixel_format in yuv_formats:
        if matrix != "bt2020nc" or range_tag not in ("pc", "tv"):
            raise ValueError("Experimental Apple Log YUV requires 10-bit BT.2020 non-constant-luminance matrix and explicit full/limited range.")
        return SourceColor(pixel_format, matrix, transfer, primaries, range_tag,
                           False, "2020_ncl", "full" if range_tag == "pc" else "limited",
                           APPLE_LOG_ENCODING)
    raise ValueError("Experimental Apple Log supports only full-range RGB16 or explicitly tagged 10-bit YUV; this pixel format is unsupported.")


def validate_input_assignment(source, selected):
    if selected not in INPUT_ENCODINGS:
        raise ValueError("Input encoding must be rec709, srgb, linear_rec709 or apple_log_bt2020")
    source_encoding = getattr(source, "input_encoding", "rec709")
    if selected == APPLE_LOG_ENCODING:
        if source_encoding != APPLE_LOG_ENCODING:
            raise ValueError("Import this source explicitly as Apple Log 1 / BT.2020 before assigning experimental Log normalization.")
        if source.color_transfer not in UNKNOWN_TAGS or source.color_primaries != "bt2020":
            raise ValueError("Experimental Apple Log 1 requires unknown transfer and explicit BT.2020 primaries; conflicting SDR/HDR tags are not overridden.")
        return
    if source_encoding == APPLE_LOG_ENCODING:
        raise ValueError("This source was explicitly imported as Apple Log 1 / BT.2020; keep its Apple Log input interpretation.")
    known = matching_input_encoding(source.color_transfer)
    if known is not None and known != selected:
        if source.color_transfer in HDR_TRANSFERS:
            raise ValueError(f"Select Rec.709 for SDR tone mapping of {HDR_TRANSFERS[source.color_transfer]} HDR.")
        raise ValueError(f"Source transfer is {INPUT_LABELS[known]}, but the clip input is {INPUT_LABELS[selected]}. "
                         f"Select {INPUT_LABELS[known]} in Input encoding before preview or export.")


def input_encoding_status(media, selected="rec709"):
    """Concise inspector copy using retained tags; rendering always re-probes."""
    try:
        validate_input_assignment(media, selected)
    except ValueError as exc:
        return str(exc)
    if selected == APPLE_LOG_ENCODING:
        return ("Experimental Apple Log 1 / BT.2020 → CutCat SDR shoulder v1 → Rec.709. "
                "Synthetic decoder validation only; not Apple Log 2 or manufacturer LUT matching.")
    if media.color_transfer in HDR_TRANSFERS:
        return HDR_SDR_STATUS.format(transfer=HDR_TRANSFERS[media.color_transfer])
    known = matching_input_encoding(media.color_transfer)
    transfer = (f"Source transfer: {INPUT_LABELS[known]}." if known else
                f"Source transfer untagged; assigned {INPUT_LABELS[selected]}.")
    primaries = ("Rec.709 primaries assumed." if media.color_primaries in UNKNOWN_TAGS else
                 f"Primaries: {media.color_primaries}.")
    return f"{transfer} {primaries} Output: SDR Rec.709."
