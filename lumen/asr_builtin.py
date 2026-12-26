"""Packaged local speech recognition. No PATH lookup or automatic downloads."""
import hashlib
import os
import sys
from pathlib import Path

from .asr import ASRCancelled, ASRConfig, ASRError, _cancelled

_RUNTIME = {
    'ggml-base.dll': '1482359d921b4c1b183d49db1d770f9b5e90d86a618b8b648d4845c2471ad6b0',
    'ggml-cpu-alderlake.dll': 'd1c5411561361f7ce71ff8455ecf01f666f581b0608fa91a1dfe7d3fd6a25bd1',
    'ggml-cpu-cannonlake.dll': '2ef36f05fa252ff4fdcb8d42ebce1ceba4f3d3de12b93bed15bdee6237dccd63',
    'ggml-cpu-cascadelake.dll': '505899aaf3f99c5d714361640f561458ea97f8a09eb0614568a66bead2115cb0',
    'ggml-cpu-haswell.dll': 'f8cf2f35a06498d783d77fde42004dd54d2f8236b0d42ac323b94bba65a603c4',
    'ggml-cpu-icelake.dll': '78ad143ee2e674d037b4840ef33b5748a0659762a26e0ae2b621c4f9451cbde8',
    'ggml-cpu-sandybridge.dll': 'ee47db7dc40fb30eca73e62a05306059c2c3c42aecddf2e8d6ad7e530069b815',
    'ggml-cpu-skylakex.dll': '164e2793897944a43ee071ce6c0b09018088bdf4dd8b14ac0755c58849cf8c50',
    'ggml-cpu-sse42.dll': '7318a9a3b95a85b2453c437b274412bbbae89e5ecdf5babb19b99edc06ded063',
    'ggml-cpu-x64.dll': 'af0f1c2f28ff9e3f472481dd969907bda85fa39d4fde17617d4bb0b389301b60',
    'ggml.dll': '894c6237ee7849843213906a2b6a0b371aaa6234048d465f206d910ae846fafb',
    'whisper-cli.exe': '95e3c0b0e778ad9499eb0125f97c1dcf437dd9eb4ea77050b043574f93c2631d',
    'whisper.dll': '792fc523c7ad16e6b9c348e30ad5e5f591165cbcf6a80ca8d0db02a38ce3eea2',
}
_MODELS = {
    'ggml-small-q5_1.bin': 'ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb',
    'ggml-base-q5_1.bin': '422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898',
}
MISSING = 'No verified local subtitle model is installed. On Windows x64 use Settings > Download local AI models in one click. Or open Settings > Local AI component setup to select existing speech files.'
INVALID = 'The local subtitle component could not be verified. No transcription was started.'


def _darwin_info(key):
    import ctypes
    # Read numeric data from this kernel, never a PATH-selected executable.
    try:
        query = ctypes.CDLL(None).sysctlbyname
        query.argtypes = (ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                          ctypes.c_void_p, ctypes.c_size_t)
        data = ctypes.create_string_buffer(256)
        length = ctypes.c_size_t(len(data))
        if query(key, data, ctypes.byref(length), None, 0) == 0:
            return data.raw[:length.value]
    except (AttributeError, OSError):
        pass
    return b''


def processor_name():
    if sys.platform == 'darwin':
        return _darwin_info(b'machdep.cpu.brand_string').rstrip(b'\0').decode('utf-8', 'replace')
    return ''


def physical_memory_bytes():
    if sys.platform == 'darwin':
        data = _darwin_info(b'hw.memsize')
        return int.from_bytes(data, sys.byteorder) if len(data) == 8 else 0
    if os.name != 'nt':
        return 0
    import ctypes
    class MemoryStatus(ctypes.Structure):
        _fields_ = [('size', ctypes.c_uint32), ('load', ctypes.c_uint32)] + [
            (name, ctypes.c_uint64)
            for name in ('total', 'available', 'page', 'available_page',
                         'virtual', 'available_virtual', 'extended')]
    status = MemoryStatus()
    status.size = ctypes.sizeof(status)
    return status.total if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else 0


def ranked_models(*, ram=None, cores=None):
    ram = physical_memory_bytes() if ram is None else ram
    cores = (os.cpu_count() or 1) if cores is None else cores
    basic = 'ggml-base-q5_1.bin'
    balanced = 'ggml-small-q5_1.bin'
    order = (balanced, basic) if ram >= 12 * 1024**3 and cores >= 8 else (basic, balanced)
    return tuple(name for name in order if name in _MODELS) or tuple(_MODELS)


def configured_root():
    raw = os.environ.get('LUMEN_ASR_HOME', '')
    if not raw and os.name == 'nt':
        raw = str(Path(os.environ.get('LOCALAPPDATA') or Path.home() / 'AppData' / 'Local')
                  / 'CutCat' / 'AI Models' / 'Speech')
    if not raw or not Path(raw).is_absolute() or raw.startswith(('/', chr(92)*2)):
        raise ASRError(MISSING)
    return Path(raw)


def packaged_asr_config(cancel=None):
    _cancelled(cancel)
    root = configured_root()
    invalid = False
    for name in ranked_models():
        managed = root / ('managed-v1-' + name.removesuffix('.bin'))
        for candidate in (managed, root):
            _cancelled(cancel)
            try:
                if (candidate / name).is_file():
                    return _verified_config(candidate, name, cancel)
            except ASRCancelled:
                raise
            except ASRError as exc:
                # Incomplete or corrupt packs must not hide another verified
                # choice. Continue ranking without modifying any installed file.
                invalid = invalid or str(exc) != MISSING
            except OSError:
                invalid = True
    _cancelled(cancel)
    raise ASRError(INVALID if invalid else MISSING)


def _verified_config(root, model, cancel=None):
    if not (root / model).is_file() or not (root / 'whisper-cli.exe').is_file():
        raise ASRError(MISSING)
    try:
        if root.resolve(strict=True) != root:
            raise ValueError()
        files = {**_RUNTIME, model: _MODELS[model]}
        installed_runtime = {p.name.casefold() for p in root.iterdir()
                             if p.suffix.casefold() in ('.exe', '.dll')}
        if installed_runtime != _RUNTIME.keys():
            raise ValueError()
        for name, expected in files.items():
            _cancelled(cancel)
            path = root / name
            if not path.is_file() or path.resolve(strict=True) != path:
                raise ValueError()
            check = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    _cancelled(cancel)
                    check.update(block)
            if check.hexdigest() != expected:
                raise ValueError()
    except ValueError as exc:
        if isinstance(exc, ASRError):
            raise
        raise ASRError(INVALID) from exc
    except OSError as exc:
        raise ASRError(INVALID) from exc
    threads = max(1, min(4, (os.cpu_count() or 1) // 2))
    return ASRConfig(root / 'whisper-cli.exe', root / model, language='auto', threads=threads)
