from lumen.update_checker import newer_release, parse_version


def test_release_versions_sort_stable_after_prerelease():
    assert parse_version('v0.9.0-beta.4') < parse_version('v0.9.0')
    assert parse_version('v0.9.0-beta.10') > parse_version('v0.9.0-beta.4')
    assert parse_version('v0.10.0-alpha.1') > parse_version('v0.9.0')


def test_newer_release_ignores_drafts_and_older_tags():
    releases = [
        {'tag_name': 'v0.9.0-beta.5', 'name': 'next',
         'html_url': 'https://example.invalid/next', 'published_at': '2026-12-20',
         'draft': False, 'prerelease': True},
        {'tag_name': 'v0.9.0-beta.6', 'name': 'draft',
         'html_url': 'https://example.invalid/draft', 'published_at': '2026-12-21',
         'draft': True, 'prerelease': True},
    ]
    result = newer_release(releases, '0.9.0-beta.4')
    assert result is not None and result.tag == 'v0.9.0-beta.5'
    assert newer_release(releases, '0.9.0-beta.5') is None


def test_desktop_release_matches_macos_bundle_and_windows_installer():
    """An installed beta must not advertise its own release as an upgrade."""
    import ast
    from pathlib import Path
    import tomllib

    from lumen import __version__
    from lumen.branding import APP_VERSION
    from scripts.macos_bundle_inputs import bundle_info

    root = Path(__file__).resolve().parents[1]
    script = ast.parse((root / 'scripts/build_windows_installer.py').read_text(encoding='utf-8'))
    defaults = [
        ast.literal_eval(keyword.value)
        for call in ast.walk(script)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
        and call.func.attr == 'add_argument' and call.args and isinstance(call.args[0], ast.Constant)
        and call.args[0].value == '--version'
        for keyword in call.keywords if keyword.arg == 'default'
    ]
    assert defaults == [APP_VERSION]
    version = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['project']['version']
    assert version == __version__ == APP_VERSION.replace('-beta.', 'b')
    assert bundle_info()['CFBundleVersion'] == version
    assert newer_release([{'tag_name': 'v' + defaults[0]}], APP_VERSION) is None
