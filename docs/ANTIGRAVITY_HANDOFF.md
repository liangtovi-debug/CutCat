# CutCat / LumenEdit Antigravity Handoff

## Canonical product name

The canonical user-facing product name is **CutCat Studio**. The Chinese product name is **剪辑猫**.

- Use `CutCat Studio` in the app title bar, menus, About dialog, installer/package names, release titles, website, screenshots, and all new documentation.
- Use `剪辑猫` only as the Chinese brand name, or as `CutCat Studio（剪辑猫）` on first mention.
- `LumenEdit-Draft` is a legacy implementation/package identifier only. Do not expose it as the current product name. If a compatibility path still requires it, label it explicitly as legacy and do not rename user data destructively.
- New executable/archive names should use the `CutCat Studio` / `CutCat-Studio` form. Name changes must be checked on both Windows and macOS before release.

## Repository

- Private repository https://github.com/liangtovi-debug/LumenEdit.git
- Branch `feat/mac-native-verified`
- Latest handoff commit `cf26ab87fbe9314d0d3461bda524a5a39efc4e50`
- All handoff commits use `[skip ci]`
- Keep the repository private
- Do not force-push
- Do not publish a release or copy the source to a public repository

## Completed sound-resource fix

The frozen Windows package contains `_internal/lumen/assets/sounds`, including the catalog files and WAV assets. The old self-test reported `Built-in sound assets are missing.`

The observed failure was Windows `WinError 5` from `Path.resolve(strict=True)` under the managed desktop sandbox. The strict resolver failed while the directory remained readable. The resolver now follows this order.

1. PyInstaller `sys._MEIPASS/lumen/assets/sounds`
2. The onedir executable `_internal/lumen/assets/sounds`
3. The executable-adjacent `lumen/assets/sounds`
4. The source-relative asset directory

Trusted frozen asset paths have a permission-limited fallback based on `os.path.realpath`. The fallback is limited to the frozen asset roots and does not use the current working directory.

## Commit chain

- `a37f150b90b7e0d23e86de4278cf6490e171807f`  
  Frozen built-in sound asset resolution
- `36dea234101d4a3dd631ce655e31e67123d130d6`  
  PyInstaller `_MEIPASS` regression
- `1b7fac19dadaeace11f626d1cc3ebfff3f99885e`  
  Trusted frozen path fallback under Windows permission restrictions
- `cf26ab87fbe9314d0d3461bda524a5a39efc4e50`  
  Strict-resolve permission regression

## Evidence already collected

- The old package sound directory contains 117 files and the three catalog manifests.
- A controlled resolver probe selected the real package path  
  `...\\_internal\\lumen\\assets\\sounds`
- A controlled package load verified 93 sound entries.
- The new helper region passed Python AST parsing.
- GitHub combined status is empty because these commits intentionally use `[skip ci]`.

## Required next steps

### 1. Refresh the Windows checkout

Use a writable Windows development environment.

```powershell
git clone https://github.com/liangtovi-debug/LumenEdit.git
Set-Location .\\LumenEdit
git switch feat/mac-native-verified
git pull --ff-only origin feat/mac-native-verified
git status --short --branch
git rev-parse HEAD
```

The expected HEAD starts with `cf26ab8`. Do not modify the old checkout at `G:\\CutCat-native-test\\LumenEdit-Latest` in place.

### 2. Run targeted source tests

Use the pinned Python 3.12 environment and the repository test dependencies.

```powershell
python -m pytest -q tests/test_sound_library.py -k "frozen_bundle_sound_root or frozen_asset_root"
python -m pytest -q tests/test_sound_library.py
```

The first command must include both frozen-root tests. Record the exact pass, skip, and failure counts.

### 3. Rebuild the Windows package

Inspect the build options first.

```powershell
python scripts/build_app.py --help
```

Build from the refreshed checkout with the repository's pinned build environment. Preserve the previous package and use a new output directory. Do not overwrite the old `34cd2bd` artifact.

### 4. Run the real frozen checks

Run the new executable, not the old package.

```powershell
<new-package>\\CutCat Studio.exe --lumen-self-test <new-output-directory>
<new-package>\\CutCat Studio.exe --lumen-runtime-check
```

The self-test must create a new `failure.json` or success report. Record the executable SHA-256 and the package archive SHA-256.

### 5. Desktop acceptance

Use the actual Windows desktop package to exercise these operations.

- launch
- import a local video from the prepared external-drive folders
- add it to the timeline
- delete and undo
- apply a color preset
- export a short H.264/AAC file
- reopen the project
- confirm the built-in sound library opens without an asset error

If Computer Use is denied, record the exact platform error. Do not substitute an old screenshot or a mock test.

### 6. Final report

Report all of the following.

- checkout path, branch, HEAD and clean-worktree result
- exact test commands and counts
- new package and executable SHA-256 values
- Windows desktop results for each operation
- blockers and unverified items
- final commit SHA with `[skip ci]`

## Known unverified items

- A newly rebuilt Windows package has not yet been produced from `cf26ab8`.
- The new frozen executable self-test has not yet been run.
- The managed Windows environment previously denied writes and returned `WinError 5` during atomic smoke-report creation.
- External host imports and long 8K stress tests remain separate validation work.


## 2026-12-31 Mac media-bin findings (documentation only)

> This section records the current behavior and the future change plan. It does **not** authorize or describe an implemented source change. Do not modify source, build packages, or publish a release until Gavin explicitly says to start.

### Observed on the current Mac build

1. **Media import remains slow**
   - Import stays on “正在检查媒体” for an unacceptably long time on real Mac material.
   - The earlier bounded concurrent probe reduced serial work but did not remove the dominant bottleneck.
   - Do not assume the remaining delay is only FFmpeg probing. Measure probe, thumbnail extraction, metadata parsing, filesystem I/O, and UI-thread work separately.

2. **Media-bin preview interaction is inconvenient**
   - A user wants to inspect a video before adding it to the timeline.
   - Single click on a media card should select and preview only.
   - Double click or an explicit “添加到时间线” action should add the selected media to the timeline.
   - Previewing must not mutate the project, timeline, undo stack, or selection in the timeline.

3. **Media thumbnails appear covered by a dark/foggy layer**
   - A Mac screenshot showed the media-bin cards uniformly darkened while the central preview remained normally exposed.
   - The source media is therefore not the likely cause. The likely class of defect is a media-card loading/disabled overlay, opacity effect, or stale state that is not cleared after the first frame becomes available.
   - The bottom gradient used to keep filenames and badges readable may remain, but it must not darken the whole thumbnail.

### Future implementation plan (not yet implemented)

#### A. Instrument before changing behavior

- Add temporary, removable timings for:
  - filesystem enumeration
  - media probe
  - first-frame/thumbnail decode
  - metadata/model parsing
  - card creation and layout
  - GUI-thread commit
- Capture counts, elapsed milliseconds, cancellation state, and cache hit/miss state without recording user media paths or media contents.
- Keep the instrumentation behind a development flag and remove or disable it before release.

#### B. Split media import into stages

1. Enumerate and create lightweight media records immediately.
2. Show the card with filename, duration placeholder, and explicit “处理中” state.
3. Generate a usable first-frame thumbnail asynchronously and replace only the image payload.
4. Load nonessential metadata after the card is interactive.
5. Keep all long-running work off the GUI thread, bounded and cancellable.
6. Cache thumbnails and probe results by a stable file fingerprint (path, size, mtime, and content hash only when required).
7. Preserve import order and ensure a failed item cannot block the rest of the batch.
8. Never show a full-card dark overlay after the first-frame result is ready.

#### C. Define media-card interaction contract

- Single click: select card, update preview pane/player, no timeline mutation.
- Double click: add to timeline using the existing add command.
- Explicit “添加到时间线” button: same command as double click.
- Enter/Space should follow the selected-card preview contract and must not unexpectedly add.
- Preview selection and timeline selection must be separate state variables.
- The preview player must show loading/error states without changing the media card into a disabled-looking state.

#### D. Thumbnail rendering contract

- Use a clear first frame as the default card image.
- Use only a bottom text/badge gradient for legibility.
- Loading state: small progress indicator or “处理中” label, not a full-card opacity veil.
- Error state: explicit error badge and retry action, not a foggy image.
- Selected state: border/highlight only; do not reduce thumbnail opacity.
- Verify that disabled-state styles are not inherited by every card through a parent widget or scroll-area overlay.

### Acceptance criteria for the next implementation

- On a real Mac batch of representative photo/video material, first card interaction is available before the complete batch finishes.
- No full-card fog/opacity layer remains after the first frame is ready.
- Single click previews without adding or changing the timeline.
- Double click and the explicit add button add exactly once and create one undo entry.
- Canceling or failing one item does not freeze the remaining import.
- Reopening the project preserves the media-bin preview state without mutating the timeline.
- Targeted tests cover staging/cancellation/cache, single-click preview, double-click add, explicit add, and overlay clearing.
- A Mac native smoke run verifies startup, preview-only click, add-on-double-click, undo, and short export.
- Only after these checks pass may the implementation be merged into the private branch and packaged.

### Non-goals until explicit approval

- No source code change has been made from this section.
- No package rebuild or public release replacement is authorized by this section.
- Do not delete user media, project files, or existing packages.

## 2026-12-31 additional product findings (documentation only)

### Package naming is still inconsistent

- The application display name has been changed to **CutCat Studio / 剪辑猫**.
- The installer, archive, downloaded package, and other outward-facing distribution names must also use the CutCat Studio naming.
- `LumenEdit-Draft` may remain only as an explicitly documented legacy internal identifier where binary compatibility requires it.
- Future acceptance must check the app title, bundle display name, executable/archive name, release asset name, website download label, and README examples as one naming matrix.
- No rename, rebuild, or release replacement is performed from this note.

### Open local-model manager is not localized

- In “开源本地模型管理中心”, the “下载” action and related text remain English regardless of the selected application language.
- This is a confirmed localization defect, not a model-download authorization decision.
- Future fix: route model-manager actions, status text, errors, progress, and empty states through the same i18n catalog as the rest of the application; switch immediately when the language preference changes.
- Future acceptance: verify Chinese and English separately, including the download button, downloading state, completed state, failure/retry state, local-import action, and model capability labels.
- Do not hard-code a translated label in the widget. Add stable translation keys and test both locale snapshots.
- No source change, build, or package publication is authorized by this documentation entry.
## 2026-12-31 error logging and one-click feedback (documentation only)

### Requirement

- When an application error occurs, CutCat must retain a useful local diagnostic record instead of silently stopping after a tool or API step.
- Provide a one-click “反馈到 GitHub” entry from the error/report surface, while keeping the user in control of what is sent.
- This is a support and observability requirement. It does not authorize automatic uploads, automatic issue creation, or source changes from this note.

### Privacy and safety contract

- Never include API keys, access tokens, cookies, authorization headers, full request bodies, or model credentials.
- Redact home-directory paths, external-drive paths, media filenames, project names, email addresses, account IDs, and other personal identifiers by default.
- Keep raw logs local. Generate a separate, reviewed diagnostic bundle for sharing.
- Before submission, show a preview of the exact redacted content and require an explicit user confirmation.
- Let the user cancel, edit the description, or save the bundle locally without sending it.

### Minimum diagnostic record

- application version and build identifier
- operating system, architecture, and locale
- event timestamp and a random correlation ID
- operation/tool name and phase (start, success, failure, cancellation)
- elapsed time and sanitized error class/message
- API endpoint host only, HTTP status, retry count, and timeout category; never credentials or request content
- a short user-entered reproduction description
- whether the failure happened during media listing, import, preview, MCP/API connection, model selection, export, or project reopen

### GitHub feedback flow

1. Capture and redact the local diagnostic event.
2. Open a review dialog with the issue title, description, version, platform, and attached redacted diagnostic bundle.
3. Default the destination to the project's verified GitHub feedback/issue channel; do not silently post.
4. Require the user to confirm the final content immediately before submission.
5. Store the created issue URL and correlation ID locally so the user can follow up.
6. If offline or unauthorized, offer export/copy of the redacted bundle instead of retrying indefinitely.

### Acceptance criteria

- A deliberately triggered test error creates a readable local event with no secrets.
- The same test error produces a preview whose redaction can be inspected before sending.
- Cancel leaves GitHub untouched.
- Confirmed submission creates one feedback item with a correlation ID and no duplicate retry.
- API/MCP failures record the phase and sanitized HTTP/error class even when no response body exists.
- The logging path must not block editing, importing, previewing, or exporting.
- Tests cover redaction, cancellation, offline fallback, duplicate prevention, and locale-specific error text.

- No source change, automatic upload, or GitHub issue submission is authorized by this documentation entry.
## 2026-12-31 MCP execution-channel integrity (documentation only)

### Observed problem

- During an external Agent's MCP operation, execution unexpectedly switched to Computer Use partway through the task.
- This makes the operation non-deterministic: the user cannot tell which tool chain is acting, what permissions apply, or whether the MCP call actually completed.

### Required behavior

- An MCP task must remain on the MCP tool chain from start to finish.
- If MCP connection, discovery, tool listing, authorization, or invocation fails, stop at that phase and report the exact phase and sanitized error.
- Never silently fall back to Computer Use, browser automation, shell actions, or another higher-privilege channel.
- A channel switch requires an explicit user-visible explanation and explicit authorization for the new channel; it must not be inferred from a timeout or missing result.
- Preserve a correlation ID across MCP discovery, tool invocation, result, cancellation, and error reporting.
- The UI must show the active execution channel and the reason for any proposed fallback before any switch occurs.

### Acceptance criteria

- A simulated MCP timeout remains an MCP failure and does not launch Computer Use.
- A missing MCP tool reports “tool discovery/invocation failed” with no unrelated action.
- A user-approved channel switch is a new, separately logged operation with its own permission check.
- Logs record the channel, phase, tool name, result status, timeout/retry count, and correlation ID without secrets.
- Cancellation stops the current channel and does not start another one automatically.

- No source change or tool-channel switch is authorized by this documentation entry.
## 2026-12-31 MCP full-control correction (documentation only)

> This section supersedes the earlier interpretation that Computer Use fallback must always be prohibited.

### Correct product goal

- CutCat's MCP should become a complete control interface for the software, not a small set of isolated tools.
- An external Agent should be able to inspect state, import media, preview, edit the timeline, manage tracks, apply effects/color/audio changes, configure AI/API/MCP, export, save/reopen projects, and receive structured results through MCP.
- The previous mid-task switch to Computer Use is evidence of incomplete MCP coverage or an MCP execution failure, not evidence that visual fallback is inherently forbidden.

### Visual-operation fallback

- Computer Use may serve as a deliberate fallback for UI actions that MCP does not yet expose, especially visual-only interactions and acceptance checks.
- The fallback must be an explicit, typed execution mode in the task state: `mcp`, `visual_fallback`, or `manual_required`.
- The Agent must state which MCP capability was missing or failed, what visual action will be attempted, and what result was observed.
- The fallback must not silently replace a failed MCP call or falsely report the MCP operation as successful.
- All fallback actions must remain within the same task correlation ID and return a structured success/failure receipt.

### Future MCP coverage plan

1. Publish a versioned capability manifest covering project state, media, preview, timeline, tracks, effects, color, audio, AI/API, MCP configuration, export, and project persistence.
2. Make every mutating tool support `dry_run`, `expected_revision`, `request_id`, cancellation, and a structured receipt.
3. Expose visual state needed by an Agent: selected item, playhead, track order/type, enabled/locked/muted state, pending operations, and visible errors.
4. Add a capability negotiation step so the Agent knows whether to stay in MCP, request visual fallback, or stop for manual action.
5. Keep visual fallback as a bounded bridge while expanding MCP until normal editing can be completed through MCP alone.

### Acceptance criteria

- A complete 8-second beauty-edit workflow can be executed and verified through MCP alone when all required capabilities are available.
- When one capability is missing, the result identifies the exact missing capability and declares `visual_fallback` before using the UI.
- A visual fallback receipt is not mislabeled as an MCP success.
- MCP and fallback actions are correlated, auditable, cancellable, and safe to retry.
- The user can see which steps were MCP-native and which used visual fallback.

- No source change or fallback execution is authorized by this documentation entry.
## 2026-12-31 repeated Codex MCP fallback reproduction (documentation only)

- Reproduction: while Codex is controlling CutCat through MCP, the task again switches to Computer Use during execution.
- Treat this as an unresolved MCP coverage/capability-negotiation defect, not as a successful MCP workflow.
- The next diagnostic receipt must capture: task correlation ID, last successful MCP tool, next requested capability, discovery result, failure/timeout status, fallback reason, visual action taken, and final result.
- The UI should expose the transition and the missing capability so the team can implement that capability in MCP instead of guessing from a screenshot.
- Do not claim the full software-control interface is complete until the same workflow finishes through MCP or the fallback is explicitly reported as partial.
- No source change or fallback execution is authorized by this documentation entry.
## 2026-12-31 MCP test-scope correction (documentation only)

- Previous statements that MCP was “全部测试” are too broad and must not be treated as proof of full software control.
- Existing tests covered registered tool behavior, targeted regressions, and selected workflows. They did not prove that an external Codex Agent can complete every end-to-end editing task through MCP alone.
- Full-control acceptance must separately cover:
  1. capability discovery and version negotiation;
  2. complete end-to-end workflows from media selection through export/reopen;
  3. tool errors, timeouts, cancellation, retries, and partial results;
  4. state synchronization between MCP receipts and the visible application;
  5. explicit fallback negotiation and its structured receipt;
  6. exact parity between the running package, MCP manifest, server implementation, and tests.
- A passing tool-level test suite must not be reported as full MCP coverage.
- Until this matrix passes, the honest status is “MCP partially verified; full external-Agent control unverified.”
- No source change or fallback execution is authorized by this documentation entry.
## 2026-12-31 music-control and documentation gap (documentation only)

### Current reproduction

- The external Agent reached a macOS file chooser while trying to locate `/Volumes/嘉呈1T/Codex/music-8s-beauty.wav`.
- The CutCat task record still showed only `list_media`; it did not report music selection, import success, or a structured MCP result.
- Computer Use therefore became a manual file-selection fallback and still did not complete the task.

### MCP capability gap

- Expose music/media selection as a first-class MCP capability: list candidate audio assets, select by stable media ID, import/add to a project, place on an audio track, and return a structured receipt.
- The receipt must include selected asset ID, project revision, target track, time range, and failure/cancellation state.
- The Agent must not need a native file chooser for an asset already visible to CutCat.
- Add end-to-end acceptance for selecting a music asset, importing it, placing it, saving/reopening the project, and reporting the result through MCP.

### Website documentation gap

- The public website currently does not provide a usable, versioned CutCat operation manual for an external Agent or user to consult.
- Documentation must not be treated as a substitute for missing MCP capabilities, but it should document the MCP manifest, supported workflows, fallback modes, error receipts, and exact version compatibility.
- Add a public, versioned “操作手册 / MCP 控制接口” section with examples, prerequisites, capability discovery, task receipts, and known limitations.
- Keep API keys, local paths, private logs, and user media out of the public manual.

- No source change, file selection, or package rebuild is authorized by this documentation entry.
## 2026-12-31 dedicated AI manual directory (documentation only)

- The CutCat website should provide a dedicated, separate directory for AI and external-Agent operation documentation; do not mix it into the ordinary user help pages.
- Proposed public path: `/ai-manual/` (the final path may be chosen during website implementation, but it must remain stable and versionable).
- The directory should include:
  - `index` / overview and supported-version matrix
  - MCP capability manifest and discovery procedure
  - project/media/preview/timeline/track/effect/color/audio/AI/API/export workflows
  - request and structured receipt examples
  - error, timeout, cancellation, retry, and revision-conflict handling
  - `visual_fallback` rules and boundaries
  - authentication and endpoint configuration without exposing secrets
  - compatibility notes for CutCat versions and desktop packages
  - machine-readable schemas alongside human-readable explanations
- Each manual version must identify the compatible CutCat build and MCP schema version.
- Keep user-specific paths, tokens, private logs, and user media out of the public folder.
- This is a documentation/site-structure requirement only; no website or source change is authorized by this entry.
## 2026-12-31 Codex 8-second beauty-edit failure evidence (documentation only)

### User task

- Requested an 8-second portrait/beauty edit with beauty treatment, color grading, and selected music.
- The task ended without a verified exported video or a structured completion receipt.

### Evidence read from the local Codex desktop logs

1. **MCP status discovery was incompatible**
   - The Codex desktop repeatedly logged `Failed to load MCP server catalog` with `unsupported app-server method: mcpServerStatus/list`.
   - Later `mcpServerStatus/list` responses were routed, but the earlier incompatibility and repeated catalog failures show that MCP discovery/routing was not a stable verified path for this task.
2. **Conversation state was lost or mismatched**
   - During the task, `host-app-server-manager` repeatedly logged `Conversation state not found` for a conversation ID while other task threads continued emitting reasoning summaries.
   - This indicates orchestration state mismatch/stale task binding, not a normal CutCat editing error.
3. **The Agent moved into visual/manual planning instead of completing through MCP**
   - Reasoning summaries show plans for media/music, beauty/color parameters, export, menu coordinate clicks, export-button coordinate tests, and macOS menu shortcuts.
   - These are planning/fallback signals, not proof that the corresponding CutCat operations succeeded.
4. **No completion evidence was found**
   - No verified export receipt, output video, final project revision, or structured MCP success result was found for this task.
   - Renderer `ResizeObserver loop completed with undelivered notifications` messages were also present, but they are secondary UI noise in this evidence and not the primary proven blocker.

### Correct conclusion

- This run failed first at the Codex/MCP discovery and conversation-state/orchestration layer, then degraded into visual/manual attempts.
- It cannot be classified as a CutCat export/render failure because the logs do not prove that a complete CutCat edit/export command was successfully invoked.
- Future acceptance must fail fast when MCP discovery or conversation binding is unstable; it must not continue with unverified visual actions and then report the task as completed.
- Required receipt fields: MCP discovery status, conversation/task ID, last successful tool, fallback mode, export command/result, output artifact hash, and final project revision.
- No source change, task retry, or package build is authorized by this documentation entry.
## 2026-12-31 retry after audio import (documentation only)

- After the user imported the audio asset and requested an MCP retry, Codex started a fresh task and reported local MCP servers as `ready`.
- The fresh task then immediately produced repeated `Conversation state not found` errors for its task ID.
- The logs also contain `fs/getMetadata` responses with `errorCode=-32603` during the same startup/inspection window.
- No verified CutCat MCP edit call, timeline mutation receipt, export receipt, or output video followed.
- This retry is therefore a failed infrastructure/orchestration retry, not a failed CutCat render and not a completed edit.
- The retry gate must require a stable conversation binding and a successful MCP capability/health check before attempting the user workflow.
- No source change, task retry, or package build is authorized by this documentation entry.