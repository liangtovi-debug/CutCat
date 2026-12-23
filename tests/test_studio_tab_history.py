import pytest
from time import monotonic
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtMultimedia import QMediaPlayer

from test_studio_playback_integration import app, make_editor, qt_primary_modifier
from test_studio_scrub_identity import media, project


def wait_picture(page, app, frame):
    deadline = monotonic() + 4.0
    while monotonic() < deadline:
        app.processEvents()
        # A fast scrub frame can arrive before the paused, full-quality one.
        # Compare the same quality level across a cold seek and a cached resume.
        if (page.video.proxy_frame == frame and page.video.proxy_is_crisp
                and not page.video.proxy_image.isNull()):
            image = page.video.proxy_image
            assert (image.width(), image.height()) == (page.project.width, page.project.height)
            return image.pixelColor(image.width() // 2, image.height() // 2).getRgb()[:3]
        QTest.qWait(10)
    pytest.fail(f'No preview for frame {frame} after switching or editing')


def switch(page, app):
    tabs = page._project_tabs.tabs
    bar = tabs.tabBar()
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton,
                     pos=bar.tabRect(tabs.indexOf(page)).center())
    app.processEvents()
    assert tabs.currentWidget() is page


def history(page, app, profile, *, redo=False):
    page.timeline.setFocus()
    app.processEvents()
    assert app.focusWidget() is page.timeline
    modifier = qt_primary_modifier(profile)
    if redo:
        modifier |= Qt.KeyboardModifier.ShiftModifier
    QTest.keyClick(page.timeline, Qt.Key.Key_Z, modifier)
    app.processEvents()


@pytest.mark.parametrize('profile', ['windows', 'macos'])
@pytest.mark.parametrize('order', [(24, 30), (30, 24)])
def test_project_tab_history_and_paused_viewer_are_isolated(
    app, make_editor, tmp_path, media, monkeypatch, request, order, profile
):
    original = make_editor(shortcut_platform=profile)
    host = original._project_tabs
    draft = type(original)(
        ui_language='en', workspace_settings=original.workspace_settings,
        shortcut_settings=original.workspace_settings, shortcut_platform=profile,
        recovery_root=tmp_path / 'draft-recovery',
    )
    request.addfinalizer(lambda: setattr(draft, 'dirty', False))
    for page, fps in zip((original, draft), order):
        p = project(media, fps)
        page.project.fps_num = fps
        page.project.width, page.project.height = p.width, p.height
        page.project.media.extend(p.media)
        page.project.clips.extend(p.clips)
        page.refresh()
        page.select_clip('clip')
    plays = []
    monkeypatch.setattr(QMediaPlayer, 'play', lambda player: plays.append(player))
    before_original = original.project.to_dict()
    original.seek_frame(24)
    before_rgb = wait_picture(original, app, 24)
    original.apply_color_field('exposure', -1.0)
    after_rgb = wait_picture(original, app, 24)
    assert after_rgb != before_rgb
    after_original = original.project.to_dict()
    host.add_draft(draft)
    draft.seek_frame(18)
    wait_picture(draft, app, 18)
    before_draft = draft.project.to_dict()
    draft.ripple_trim_end_selected()
    after_draft = draft.project.to_dict()
    assert after_draft != before_draft

    history(draft, app, profile)
    assert draft.project.to_dict() == before_draft
    assert original.project.to_dict() == after_original
    history(draft, app, profile, redo=True)
    assert draft.project.to_dict() == after_draft
    assert original.project.to_dict() == after_original

    switch(original, app)
    assert original.timeline.playhead == 24
    assert wait_picture(original, app, 24) == after_rgb
    history(original, app, profile)
    assert original.project.to_dict() == before_original
    assert wait_picture(original, app, 24) == before_rgb
    history(original, app, profile, redo=True)
    assert original.project.to_dict() == after_original
    assert wait_picture(original, app, 24) == after_rgb
    assert draft.project.to_dict() == after_draft
    assert not plays




def test_closing_active_draft_restores_original_viewer(app, make_editor, tmp_path, media):
    original = make_editor()
    host = original._project_tabs
    p = project(media, 30)
    original.project.media.extend(p.media)
    original.project.clips.extend(p.clips)
    original.refresh()
    original.seek_frame(24)
    before_rgb = wait_picture(original, app, 24)
    draft = type(original)(
        ui_language='en', workspace_settings=original.workspace_settings,
        shortcut_settings=original.workspace_settings, shortcut_platform='windows',
        recovery_root=tmp_path / 'empty-draft-recovery',
    )
    host.add_draft(draft)
    host.tabs.tabCloseRequested.emit(host.tabs.indexOf(draft))
    app.processEvents()
    assert host.tabs.currentWidget() is original
    assert original.timeline.playhead == 24
    assert wait_picture(original, app, 24) == before_rgb


@pytest.mark.parametrize('space',['rgb','gbr'])
def test_limited_rgb_preview_keeps_original_path(tmp_path, monkeypatch, media, space):
    from lumen.ui_quick_monitor import _resolve_proxies
    from lumen.proxy_media import ProxyMediaStore
    media.color_range = 'tv'
    media.color_space = space
    source = media.path
    monkeypatch.setattr(ProxyMediaStore, 'resolve', lambda *args: tmp_path/'unexpected.mp4')
    assert _resolve_proxies(project(media,30),tmp_path).media[0].path == source
