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
