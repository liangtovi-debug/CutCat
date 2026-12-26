"""Keep long timeline graphs and media names out of the OS command line."""
from __future__ import annotations

from collections import Counter
import hashlib
from pathlib import Path
import platform
import re
import sys
from subprocess import list2cmdline

# Leave room below CreateProcessW's 32,767 UTF-16 code units, including its NUL.
_COMMAND_BUDGET = 30000
_STREAM = re.compile(r'(?<!\\)\[(\d+):(V|a):0\]')


def _fits(args):
    return len(list2cmdline([str(a) for a in args]).encode('utf-16-le')) // 2 < _COMMAND_BUDGET


def _parse_inputs(inputs):
    global_options = []
    paths = []
    i = 0
    while i < len(inputs):
        if inputs[i:i + 3] == ['-protocol_whitelist', 'file,pipe', '-i']:
            paths.append(inputs[i + 3])
            i += 4
        elif inputs[i] == '-cpuflags':
            global_options.extend(inputs[i:i + 2])
            i += 2
        else:
            raise ValueError(f'Unsupported input option for a long timeline: {inputs[i]}')
    return global_options, paths


def _filter_filename(path):
    # AVOption parsing and filtergraph parsing each consume one escape level.
    def escape(value, chars):
        return ''.join(('\\' if c in chars else '') + c for c in value)
    return escape(escape(Path(path).as_posix(), "\\': \t\r\n"), "\\'[],; \t\r\n")


def _file_sources(graph, paths):
    """Source local streams inside the graph; each common stream is decoded once."""
    uses = Counter((paths[int(m[1])], m[2]) for m in _STREAM.finditer(graph))
    labels = {}
    sources = []
    for index, ((path, kind), count) in enumerate(uses.items()):
        video = kind == 'V'
        label = f'fileinput{index}_'
        labels[path, kind] = label
        source = ('movie' if video else 'amovie') + '=filename=' + _filter_filename(path)
        source += f':streams={kind}\\\\:0' + r':dec_threads=1:format_opts=protocol_whitelist=file\,pipe'
        if video:
            # These are the compiler's CFR Matroska graded, sticker or transition files.
            # Unlike a CLI input, movie marks EOF at the last frame's PTS. Supply
            # its final interval so fps forwards even a one-frame cut exactly once.
            # Restore the Matroska millisecond clock after establishing that EOF.
            source += ',tpad=stop=1:stop_mode=clone,fps=fps=source_fps,settb=1/1000'
        if count > 1:
            source += ',' + ('split=' if video else 'asplit=') + str(count)
        sources.append(source + ''.join(f'[{label}{i}]' for i in range(count)))
    consumed = Counter()

    def replace(match):
        key = paths[int(match[1])], match[2]
        index = consumed[key]
        consumed[key] += 1
        return f'[{labels[key]}{index}]'

    return ';'.join([*sources, _STREAM.sub(replace, graph)])


def needs_serial_ffv1(profile):
    # An intermittent crash was observed in FFmpeg 7.1.5's FFV1 input
    # decoder during automatic AV1 delivery on Apple Silicon.
    return (profile == 'av1_8bit' and sys.platform == 'darwin'
            and platform.machine().lower() in ('arm64', 'aarch64'))


def _decoder_args(inputs, serial_segments):
    if not serial_segments:
        return inputs
    result = []
    for i, token in enumerate(inputs):
        if token == '-i' and inputs[i + 1] in serial_segments:
            result.extend(('-threads:v', '1'))
        result.append(token)
    return result


def render_command(prefix, inputs, graph, suffix, cache_dir, cache_lock, *, force_file=False,
                   serial_segments=None):
    # Only graded FFV1 caches. Preserve the compiler's original input list
    # for parsing and remapping, and budget the actual expanded command.
    expanded = _decoder_args(inputs, serial_segments)
    inline = [*prefix, *expanded, '-filter_complex', graph, *suffix]
    if not force_file and inputs.count('-i') <= 32 and _fits(inline):
        return inline

    graph_dir = Path(cache_dir).resolve()
    # Discard unused streams and open each repeated physical file once. This
    # matters even for a short path: hundreds of idle decoder pools exhaust RAM.
    graph_option = ['-/filter_complex', str(graph_dir / ('0' * 64 + '.ffgraph'))]
    if inputs.count('-i') > 32 or not _fits([*prefix, *expanded, *graph_option, *suffix]):
        flags, paths = _parse_inputs(inputs)
        indices = {}
        def remap(match):
            path = paths[int(match[1])]
            index = indices.setdefault(path, len(indices))
            return f'[{index}:{match[2]}:0]'
        graph = _STREAM.sub(remap, graph)
        inputs = list(flags)
        for path in indices:
            inputs.extend(['-protocol_whitelist', 'file,pipe', '-i', path])
        expanded = _decoder_args(inputs, serial_segments)
        if len(indices) > 32 or not _fits([*prefix, *expanded, *graph_option, *suffix]):
            graph = _file_sources(graph, list(indices))
            expanded = flags

    data = graph.encode('utf-8')
    graph_file = graph_dir / (hashlib.sha256(data).hexdigest() + '.ffgraph')
    with cache_lock:
        if not graph_file.is_file():
            try:
                graph_file.write_bytes(data)
            except OSError:
                graph_file.unlink(missing_ok=True)
                raise
    return [*prefix, *expanded, '-/filter_complex', str(graph_file), *suffix]
