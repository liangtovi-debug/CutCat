"""Pinned CPU runtime/model identity for the prepared Windows editing-test build."""
from __future__ import annotations

import os
from pathlib import Path
import platform

from .asr_builtin import configured_root
from .asr import ASRError
from .file_identity import is_plain_file
from .local_ai import LocalModelRecord, ModelFile

# Official ggml-org b11429 Windows CPU x64 ZIP:
# SHA-256 1283323272b04cd07905816a597a0da810918102de958f4ff6f7bbaa70ed2efe
_RUNTIME = {
    "ggml-base.dll": (803328, '19b7666b4cd7dc01e219e247783ffd1979694d6f1635bbf3209ae5fa0fc169c0'),
    "ggml-cpu-alderlake.dll": (1434624, '176045703530b923eb565052d9c622e1453c7013ac11823926f89260768cdddd'),
    "ggml-cpu-cannonlake.dll": (1614336, 'c9723eab21d1d80e38f3791088739c56a8a36f7db5ad2340811eac2d3fd45af7'),
    "ggml-cpu-cascadelake.dll": (1598976, '1db7a13737763d444c278ac218ad9dc5dc850e1fcd98bc07ece307ae6f64dda6'),
    "ggml-cpu-cooperlake.dll": (1608704, '482a40664f87b8e94bdab53c13b14fa6b722ffd743a7a7c4fa7d5cec6ed44852'),
    "ggml-cpu-haswell.dll": (1439232, '8022a1d17a56f537b956683a484dc1a0f95ab4b01e95b4c57d53bb1e6c3e529f'),
    "ggml-cpu-icelake.dll": (1606144, 'c096a02ec4a9fecca14a14bd9ed5d6c9fa7569cc2a678b08dd1978646abe1e2a'),
    "ggml-cpu-ivybridge.dll": (1314816, '1792967edf602b0a459cbb519e71a3037fba5854ba273b8328467c9d9dc201f1'),
    "ggml-cpu-piledriver.dll": (1307648, 'b47a82e5d9087f03a54a840e848e4f2e0b44312309065e60b8d0cd421202233c'),
    "ggml-cpu-sandybridge.dll": (1289728, '007dc9fca693bf1e3941c1d46bb273de587c2d0947625884ccd68154d190e03c'),
    "ggml-cpu-sapphirerapids.dll": (1885696, '72b1203f01d4aa12f22d45415d91dc046f15e3eb3da49f7110b59c888bee9978'),
    "ggml-cpu-skylakex.dll": (1608192, 'ccf578111e9688c2c51f0279ab4e56351fa084f7d6e43e7c091d961fdbb03081'),
    "ggml-cpu-sse42.dll": (915456, '740d3e84289733501b70274904c9d1135bdc579babf7c82825f5ae0133e5afbd'),
    "ggml-cpu-x64.dll": (908288, 'b1089f3ad0cc1363519c3583b033648cf471297bdd5482e72c71dcf5c5cb0765'),
    "ggml-cpu-zen4.dll": (1615360, '7f257519148e3b81fc718acad0f7afcd381d2b429fe0032a1f97e365d7ff2db5'),
    "ggml-rpc.dll": (168960, '7ba393c88878711014e57bfe77a45ec99bbcc106f945baec1c90614370dd9459'),
    "ggml.dll": (79872, '2dc74873c47a09294431af997f7d5c31bdbc0eafc49c2c30ea03b7331c1a5c3c'),
    "libomp.dll": (768000, 'a12116ba72d1d6820407cf30be23da04ce79d6bb8a71a5ee71759c5a1faa6f1c'),
    "llama-batched-bench-impl.dll": (61952, 'fffda75084850c467df634417ac29b0aa814146021f334cd18d91a16e97b3048'),
    "llama-bench-impl.dll": (403968, '34e052bc21d7e81a174c4cb2f48aa93b26863a2fb6f326d70e17c732179b55ae'),
    "llama-cli-impl.dll": (3315712, '5dc73fb3fecc0da17f6b18999a4516e6e346dcc0e1cff10379ab16a4fca182cc'),
    "llama-common.dll": (7924224, 'cb5011455243a8b6a91fed00fbb33d93fdb53fa7c417fc59f27a004af85d7d9b'),
    "llama-completion-impl.dll": (136192, '92c753b5d1328540a43349466f892abbd34c3f902351f19b0aa58bc1752a97af'),
    "llama-completion.exe": (9216, 'aaf0bba4723883b8a4f25e9d02bb23802cad1cc5f5cb2aab53098691bf7c4c0d'),
    "llama-fit-params-impl.dll": (43008, 'b92509e2088e1fd2e4b0a3be809dc014019ed6430987ae6d30a2bae14ecf69ca'),
    "llama-perplexity-impl.dll": (197632, '7c07c54f84dfa2c6503e83f6f2bfe9788e7f0d00280517f10e7deddcf38beb99'),
    "llama-quantize-impl.dll": (137216, 'a46a92fcd97eaf4db39a7460f48b744387ce257c02fa48f43f591f086d4f9f1a'),
    "llama-server-impl.dll": (9170944, '8bdf535224880cf5b919ada99e6cb225338cce4d444b8e5b4acd1e2bb10bc0a0'),
    "llama.dll": (3311616, '48d2b52f4d6b2d7db2ca4698edbb95ecb4511b792396c566e1340668b6415a71'),
    "mtmd.dll": (1795072, '817ba2841e73b9ef1170f2e235d30ef4cca5d4ec520a4817ca60e3737cff79ad'),
}
_DLLS = set(_RUNTIME) - {'llama-completion.exe'}
_MODEL = 'Qwen3.5-0.8B-Q4_0.gguf'
_MODEL_SIZE = 563036064
_MODEL_HASH = '57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf'
_PACK_ID = 'built-in-movie-planner-win-cpu-b11429-qwen35-q4'


def pack_root():
    if os.name != 'nt' or platform.machine().lower() not in ('amd64', 'x86_64'):
        return None
    try:
        return configured_root().parent / 'movie-plan-runtime'
    except ASRError:
        return None


def _plain_with_size(path, size):
    st = path.lstat()
    return is_plain_file(st) and st.st_size == size


def _runtime_paths(folder):
    installed = {p.name.casefold() for p in folder.iterdir()
                 if p.suffix.casefold() in ('.exe', '.dll')}
    return set(_RUNTIME) == installed


def packaged_movie_model_record():
    """Discovery is stat-only: inference still verifies all pinned bytes."""
    root = pack_root()
    if root is None:
        return None
    runtimes = root / 'runtime'
    exe = runtimes / 'llama-completion.exe'
    model = root / _MODEL
    try:
        if not _runtime_paths(runtimes):
            return None
        if not all(_plain_with_size(runtimes / name, size) for name,(size,_) in _RUNTIME.items()):
            return None
        if not _plain_with_size(model, _MODEL_SIZE):
            return None
    except OSError:
        return None
    size, digest = _RUNTIME[exe.name]
    return LocalModelRecord(_PACK_ID, 'subtitle-assistant', 'CutCat built-in Qwen3.5 0.8B (offline)',
                            (ModelFile('model',str(model),_MODEL_HASH,_MODEL_SIZE),
                             ModelFile('runtime',str(exe),digest,size)), '2026-11-28T00:00:00Z',
                            'ggml-org llama.cpp b11429 Windows CPU x64 / Qwen3.5-0.8B-Q4_0 pinned GGUF',
                            'llama.cpp MIT; Qwen3.5 GGUF Apache-2.0; upstream notices apply')


def requires_pack_pins(record, runtime):
    root = pack_root()
    return record.id == _PACK_ID or (root is not None and runtime.parent == root / 'runtime')


def bundle_dependencies(record, runtime):
    """A pinned binary must never acquire an unpinned neighbouring DLL."""
    expected = packaged_movie_model_record()
    if expected is None or expected != record:
        raise ValueError('The built-in local movie model is missing or unverified.')
    return tuple(ModelFile('dependency', str(runtime.parent / name), _RUNTIME[name][1],
                           _RUNTIME[name][0]) for name in sorted(_DLLS))


def bundle_layout_current(runtime):
    try:
        return _runtime_paths(runtime.parent)
    except OSError:
        return False
