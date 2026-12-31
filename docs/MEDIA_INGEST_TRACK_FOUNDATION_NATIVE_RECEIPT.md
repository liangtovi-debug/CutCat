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

## Known boundaries

- The Mac archive still uses the legacy internal filename `LumenEdit-Draft-macOS.tar.gz`; it is not the final unified package naming pass.
- The build is unsigned/unnotarized and still requires external FFmpeg/ffprobe as documented by the build script.
- Windows native pytest, frozen smoke, and package rebuild remain pending until a writable Windows environment is available.
- Real Premiere, DaVinci Resolve, CapCut, and Final Cut Pro host-import acceptance remains separate work.
- No claim is made that the closed-source CapCut or Wink research directories were available to this build or copied into it.
