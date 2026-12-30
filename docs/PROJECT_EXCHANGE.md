# CutCat Studio Cross-Platform Project Exchange Service (`lumen/project_exchange.py`)

## Overview

CutCat provides an independent, atomic, versioned **Project Exchange Service** (`File → Export & Interchange → Project Exchange Package…`) decoupled from ordinary MP4 delivery. Instead of forging proprietary closed project files, CutCat compiles its unified internal timeline model into open interchange standards in one click:

1. **Public FCPXML 1.10 (`timeline.fcpxml`)** — rational frame durations (`24`, `25`, `29.97`, `30`, `50`, `59.94`, `60` fps), unified asset IDs, RFC-3986 file URIs (Windows drive, Windows UNC, POSIX/macOS, Unicode/CJK & special characters), multi-lane video & audio tracks, trims/splits/order, audio gain/mute/fades, basic spatial transforms & opacity, and timeline markers.
2. **Standard Interchange XML v5 (`timeline_xmeml.xml`) + CMX 3600 EDL (`timeline.edl`)** — standards-compliant `xmeml version="5"` multi-track video/audio interchange XML (separate from FCPXML 1.x) plus a resilient primary-track CMX 3600 EDL fallback.
3. **OpenTimelineIO (`timeline.otio`)** — `Timeline.1` / `Stack.1` / `Track.1` / `Clip.1` / `Gap.1` / `ExternalReference.1` / `Marker.2`.
4. **Universal Media Handoff Bundle (`handoff_bundle/`)** — `media_manifest.json` (UTF-8), `subtitles.srt`, `markers.csv`, optional copied portable source media (`media/` with SHA-256), optional pre-rendered complex plates (`handoff_bundle/prerendered/*.mp4`), and `HANDOFF_README.md`.
5. **Compatibility Report (`compatibility_report.json` + `compatibility_report.md`)** — explicitly maps every preserved capability, pre-rendered plate, degraded/unsupported effect (by `clip_id` and `effect_id`), and offline/missing media path for relinking.

## Safety & Non-Destructive Guarantees

- **Zero overwrite**: each export creates an auto-incremented `<project>_exchange_v001`, `_v002`, `_v003` folder. Original projects, source media, and prior exports are never modified.
- **Atomic staging & rollback**: files are written and validated (UTF-8, XML well-formedness, JSON parsing) inside a hidden temporary staging directory before being published via atomic directory rename; any failure cleans up the staging directory and leaves zero partial XML files.

## Verification Boundary

- Automated tests verify schema validity, rational timing across all 7 frame rates, multi-track video/audio attributes, UNC/CJK/special-character URI encoding, portable media copy deduplication, pre-rendering, 3× version increment without overwrite, and rollback on failure.
- Real third-party desktop NLE import testing must be conducted inside the respective installed target editors and recorded separately; automated schema validation does not claim real host-app verification.
