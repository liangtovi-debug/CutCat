# Media Ingest / Track Foundation Native Receipt

## Scope

This receipt covers the CutCat media-ingest, track-boundary, and vendor-neutral portrait-state changes on the private branch `feat/media-ingest-track-foundation`.

It does not claim that the Windows package has been rebuilt or that the third-party research folders were copied into the product.

## Source

- Repository: `liangtovi-debug/LumenEdit` (private)
- Branch: `feat/media-ingest-track-foundation`
- Commit: `8bac0fbdf57d9b228dbc1d88133eb58fcf9cece7`
- Base: `feat/mac-native-verified` at `b0b7c98ecfe8b08e2e6348a72b49741bb5c2cde5`

## Mac native validation

Environment:

- macOS 27.0 Apple Silicon (`arm64`)
- CPython 3.12.12
- PySide6 6.8.3
- PyInstaller 6.12.0

Targeted and related regression command:

```text
python -m pytest \
  tests/test_media_bins_model.py \
  tests/test_media_bins_persistence.py \
  tests/test_media_bins_signal.py \
  tests/test_media_bins_ui.py \
  tests/test_media_bins_workflow.py \
  tests/test_media_track_contract.py \
  tests/test_portrait_effect_state.py \
  tests/test_track_edit_locks_model.py \
  tests/test_timeline_audit_regressions.py \
  tests/test_davinci_wheels_mask_fxtrack_compound.py -q
```

Result: **334 passed, 1 deprecation warning**.

Frozen build and re-extracted smoke:

- `passed=true`
- `frozen=true`
- elapsed: 29.657 seconds
- archive: `LumenEdit-Draft-macOS.tar.gz`
- archive SHA-256: `59919fff42c9caec636393696e6db88306f4c182132711b8787cb87e2fd59f26`
- executable SHA-256: `e9f2f9d77b55b0b57175f12f09eb1a7b67b324d245430ae1d916a724de6631d8`
- built source commit in receipt: `8bac0fbdf57d9b228dbc1d88133eb58fcf9cece7`
- tracked files in frozen provenance: `2038`
- video frames received: `6`
- locales exercised: `zh-CN`, `en`
- caption shaping: FriBidi `1.0.18`, RAQM `0.11.0`
- caption, LUT, constant-retime, stabilization, restoration, and color-pipeline checks: passed in the frozen receipt

## Windows 11 native validation (completed)

Environment:

- Windows 11 x64 (`10.0.26300`)
- CPython 3.12.8
- PySide6 6.8.3
- PyInstaller 6.12.0
- Verified FFmpeg / ffprobe 8.1

Audit fixes applied on `c1af7c82fd59dad1eba72382d6cbd1438ea29c98` before packaging:

- Wired `clear_pending` into `job.finished`, `job.failed`, and project session switches (`refresh_media_browser`), and added `_media_pending` to `_media_browser_signature` so failed/cancelled/switched imports never leave stale placeholders.
- Added 6 missing `zh-CN` UI catalog translations in `lumen/i18n_catalog_studio_ui.py` (`Checking media… · {name}`, `Reading metadata…`, and 4 Model Hub download strings) required by `tests/test_i18n_coverage.py`.
- Registered `tests/test_media_track_contract.py` and `tests/test_portrait_effect_state.py` in `scripts/windows_full_costs.json` required by `tests/test_desktop_ci_policy.py`.

Targeted, CI-policy, i18n, sound-library, and Model Hub regression results:

- 13-module media/track/timeline/i18n/CI/sound suite: **473 passed, 0 failed** (`171.47s`)
- 5-module Windows x64 Model Hub & component-setup suite: **48 passed, 9 skipped (macOS-only), 0 failed** (`66.27s`)
- Combined source verification: **521 passed, 0 failed**

Frozen Windows build and re-extracted smoke (`G:\CutCat-native-test\qa-studio34-c1af7c8`):

- `--lumen-runtime-check`: `returncode=0`
- `scripts/run_native_smoke.py` (`--lumen-self-test`): `success=true`, `returncode=0`, `passed=true`, `frozen=true`, `clean=true`, elapsed `121.375s`
- Built source commit in frozen provenance: `c1af7c82fd59dad1eba72382d6cbd1438ea29c98` (`tracked_files=2039`)
- Archive: `CutCat-Studio-Beta-Windows-c1af7c8.zip` (`174,511,569` bytes / `166.43 MB`)
- Archive SHA-256: `d1676b94646601cce9a83361c5060a8072409ba41de2d76e86abe78bfa532935`
- Executable: `CutCat Studio.exe` (`12,586,026` bytes)
- Executable SHA-256: `15f433d62833e6e5fbaeaf3272d7c5dd26ef34c44490bdc8e6a1ca8c2c4d4c6a`
- Bundled sound verification: `109` bundled + `16` extended (`0` asset errors)

Real Windows 11 desktop 8-operation acceptance on frozen `CutCat Studio.exe` (`c1af7c8`):

1. Launch & Project Manager entry: **PASS**
2. External-drive 4K video import (`G:\妮妮\影片\C9915.MP4`, `3840×2160`, `5.51s`): **PASS** (`SAW_PLACEHOLDER=True` — verified live localized `正在读取媒体… · C9915.MP4` non-interactive placeholder cannot enter timeline while probing, then transitions cleanly in place to `C9915.MP4 5.51秒 · 3840×2160`)
3. Add to `V1` timeline (`00:00:00:00 / 00:00:05:15`, `bt2020nc` live preview): **PASS**
4. Delete (`00:00:00:00`) and Undo (`00:00:05:15` + auto-reselected clip): **PASS**
5. Apply color preset (`青橙电影`, verified in UI and saved `.lumen` JSON grade): **PASS**
6. Export H.264/AAC MP4 (`desktop_accept.mp4`, `3,570,310` bytes, `ffprobe` verified `h264 1280×720` + `aac`, `5.5s`): **PASS**
7. Cold relaunch & reopen `.lumen` project (`0` error modals, timeline/media/grade restored): **PASS**
8. Built-in sound library (`108` visible waveform items, `0` asset errors): **PASS**

## Known boundaries

- The Mac archive still uses the legacy internal filename `LumenEdit-Draft-macOS.tar.gz`; it is not the final unified package naming pass.
- Builds are unsigned/unnotarized and still require external FFmpeg/ffprobe as documented by the build script.
- Third-party external editing host software import acceptance, physical speaker listening tests, and Apple notarization remain separate work.
- No closed-source third-party code, binary assets, or proprietary resources were copied into the product.
