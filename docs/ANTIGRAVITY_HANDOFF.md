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
