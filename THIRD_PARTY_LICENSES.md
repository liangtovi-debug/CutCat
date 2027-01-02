# Third-Party Licenses & Commercial SBOM Ledger (CutCat Studio)

CutCat Studio is built with cleanly separated, dynamically linked open-source components to ensure full license transparency and compliance.

| Component | Version / ABI | License | Linkage / Deployment Model | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Python Runtime** | 3.12.x | PSF-2.0 | Embedded runtime | Permissive Python Software Foundation License |
| **PySide6 / Qt 6** | 6.8.3 | LGPL-3.0 | Dynamically linked shared libraries | Qt shared DLLs/dylibs remain replaceable per LGPL-3.0 §4 |
| **Qt-Bundled FFmpeg Shared Libraries** (`avutil-59`, `avcodec-61`, `avformat-61`) | FFmpeg 7.1.1 ABI | LGPL-2.1+ | Dynamically loaded from PySide6 runtime via `cutcat_native_graph.dll` & `cutcat_qtav.dll` | Zero static linking; no second FFmpeg runtime copied |
| **External FFmpeg / FFprobe CLI** | 6 / 7 / 8 | LGPL / GPL (user-supplied) | Separate external executable process (`subprocess`) | Not bundled inside CutCat binary archives; user supplies or installs independently |
| **NumPy** | 2.2.4 | BSD-3-Clause | Python wheel | Permissive |
| **OpenCV (`opencv-python-headless`)** | 5.1.0 | Apache-2.0 | Python wheel | Permissive |
| **Pillow** | 13.0.0 | HPND / MIT-CMU | Python wheel | Permissive |
| **fontTools** | 4.61.1 | MIT | Python wheel | Permissive |
| **GNU FriBidi** | 1.0.18 | LGPL-2.1+ | Dynamically loaded `fribidi.dll` / `libfribidi.dylib` with bundled `COPYING`, `BUILDING.txt`, and source tarball | Complete LGPL-2.1 corresponding source shipped in `lumen/assets/native/fribidi` |
| **OpenColorIO (OCIO)** | 2.6.0 | BSD-3-Clause | Dynamically loaded shared library | Permissive |
| **DirectML / ONNX Runtime (Optional)** | User-opt-in | MIT / Microsoft DirectML Redist | Optional dynamically loaded runtime | Neural model weights are never bundled without explicit user download & SHA-256 verification |
| **Built-in Sound Library (`lumen/assets/sounds`)** | 109+ assets | CC0-1.0 | Local audio assets | Public Domain Dedication |
| **CutCat Studio Application Source** | `v0.9.0-beta.15` | CutCat Free / No-Sale License (`LICENSE`) | Application codebase | Free to use, modify, and redistribute without sale; creator video outputs are 100% owned by the creator |

---

*For full license texts, see `LICENSE`, `docs/LICENSING.md`, and bundled `COPYING` / `receipt.json` notices inside the application directory.*
