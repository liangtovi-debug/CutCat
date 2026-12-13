import os
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox

from lumen.color import apply_grade, apply_lut, load_cube
from lumen.color_pro import export_grade_to_cube_lut
from lumen.model import Grade
from lumen.qualifier import QualifierSettings
from test_studio_exact_drop import seed
from test_studio_playback_integration import app, make_editor


def test_cube_export_keeps_existing_file(tmp_path):
    out = tmp_path / "favorite.cube"
    out.write_bytes(b"original look")
    with pytest.raises(FileExistsError):
        export_grade_to_cube_lut(Grade(), out)
    assert out.read_bytes() == b"original look"


@pytest.mark.parametrize("spatial", [{"window_shape": "ellipse"}, {"matte_morphology": .5}, {"matte_smoothing": .5}])
def test_cube_rejects_grade_depending_on_pixels_or_position(tmp_path, spatial):
    out = tmp_path / "spatial.cube"
    grade = Grade(qualifier=QualifierSettings(enabled=True, exposure=.6, **spatial))
    with pytest.raises(ValueError, match="cannot store"):
        export_grade_to_cube_lut(grade, out)
    assert not out.exists()


def test_cube_ui_reopens_valid_rec709_look_on_its_grid(make_editor, tmp_path, monkeypatch):
    w = make_editor()
    clip = seed(w, tmp_path)
    grade = Grade(contrast=1.15, saturation=.8, temperature=.08,
                  qualifier=QualifierSettings(enabled=True, exposure=.12))
    w.edit(lambda: w.editor.update_clip(clip.id, grade=grade))
    w.select_clip(clip.id)
    before, revision = w.project.to_dict(), w.editor.revision

    def choose(*a, **kw):
        assert kw["options"] & QFileDialog.Option.DontConfirmOverwrite
        return str(tmp_path / "new-look"), ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    out = w.export_grade_cube_lut()
    assert out == tmp_path / "new-look.cube"
    pixels = np.array([[[0.125, .5, .25], [.625, .125, .5], [.5, .75, .375]]], dtype=np.float32)
    np.testing.assert_allclose(apply_lut(pixels, load_cube(out)),
                               np.clip(apply_grade(pixels, grade), 0, 1), rtol=0, atol=1e-6)
    assert w.project.to_dict() == before and w.editor.revision == revision


def test_lut_dialog_does_not_export_stale_grade(make_editor, tmp_path, monkeypatch):
    w = make_editor()
    clip = seed(w, tmp_path)
    out = tmp_path / "stale.cube"

    def choose(*a, **kw):
        w.edit(lambda: w.editor.update_clip(clip.id, grade=Grade(contrast=1.6)))
        return str(out), ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", choose)
    assert w.export_grade_cube_lut() is None
    assert not out.exists()
    assert "project changed" in w.statusBar().currentMessage().lower()


def test_cube_collision_at_publication_does_not_leave_staged_file(tmp_path, monkeypatch):
    out = tmp_path / "race.cube"
    publish = os.rename if os.name == "nt" else os.link

    def race(src, dst, **kw):
        if Path(dst) == out:
            out.write_bytes(b"late arrival")
        return publish(src, dst, **kw)

    monkeypatch.setattr(os, "rename" if os.name == "nt" else "link", race)
    with pytest.raises(FileExistsError):
        export_grade_to_cube_lut(Grade(), out)
    assert out.read_bytes() == b"late arrival"
    assert list(tmp_path.iterdir()) == [out]




def test_spatial_grade_is_explained_before_choosing_destination(make_editor, tmp_path, monkeypatch):
    w = make_editor()
    clip = seed(w, tmp_path)
    grade = Grade(qualifier=QualifierSettings(enabled=True, exposure=.6, window_shape="rectangle"))
    w.edit(lambda: w.editor.update_clip(clip.id, grade=grade))
    w.select_clip(clip.id)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warnings.append(a[2]))
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **kw: pytest.fail("Incompatible grade opened save dialog"))
    assert w.export_grade_cube_lut() is None
    assert len(warnings) == 1 and "windows or spatial mask adjustments" in warnings[0]
    assert w.selected_clip().grade == grade


def test_inactive_spatial_settings_do_not_block_cube_export(tmp_path):
    out = tmp_path / "inactive.cube"
    grade = Grade(qualifier=QualifierSettings(enabled=False, exposure=.6, window_shape="ellipse"))
    assert export_grade_to_cube_lut(grade, out) == out
    assert np.isfinite(apply_lut(np.zeros((1, 1, 3), dtype=np.float32), load_cube(out))).all()




def hard_luma_grade():
    return Grade(qualifier=QualifierSettings(
        enabled=True, hue_enabled=False, saturation_enabled=False,
        luma_low=.515625, luma_softness=0, exposure=1,
    ))


def test_cube_reloaded_luma_key_is_approximate_between_grid_points(tmp_path):
    grade = hard_luma_grade()
    out = export_grade_to_cube_lut(grade, tmp_path / "hard.cube")
    pixels = np.array([[[.5078125] * 3, [.5234375] * 3]], dtype=np.float32)
    expected = np.clip(apply_grade(pixels, grade), 0, 1)
    lut = load_cube(out)
    np.testing.assert_allclose(expected, [[[.5078125] * 3, [1.] * 3]], atol=1e-6, rtol=0)
    np.testing.assert_allclose(apply_lut(pixels, lut),
                               [[[.630859375, .625, .630859375],
                                 [.880859375, .875, .880859375]]], atol=1e-6, rtol=0)


def test_cube_reloaded_smooth_grade_matches_interior_ramp(tmp_path):
    grade = Grade(exposure=.1, contrast=1.05)
    out = export_grade_to_cube_lut(grade, tmp_path / "smooth.cube")
    v = np.linspace(.09, .78, 163, dtype=np.float32)
    pixels = np.stack((v, v * .85 + .05, v * .65 + .12), axis=-1)[None]
    np.testing.assert_allclose(apply_lut(pixels, load_cube(out)),
                               np.clip(apply_grade(pixels, grade), 0, 1), atol=1e-6, rtol=0)


@pytest.mark.parametrize("disposition", ["decline", "stale"])
def test_approximation_warning_precedes_file_dialog(make_editor, tmp_path, monkeypatch, disposition):
    w = make_editor()
    clip = seed(w, tmp_path)
    w.edit(lambda: w.editor.update_clip(clip.id, grade=hard_luma_grade()))
    w.select_clip(clip.id)
    questions = []
    btn = QMessageBox.StandardButton

    def ask(parent, title, message, buttons, default):
        questions.append(message)
        assert buttons == btn.Yes | btn.No and default == btn.No
        if disposition == "decline":
            return btn.No
        w.edit(lambda: w.editor.update_clip(clip.id, grade=Grade(contrast=1.6)))
        return btn.Yes

    monkeypatch.setattr(QMessageBox, "question", ask)
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda *a, **kw: pytest.fail("Unconfirmed or stale grade opened file picker"))
    assert w.export_grade_cube_lut() is None
    assert len(questions) == 1 and "export the video instead" in questions[0].lower()
    if disposition == "stale":
        assert "project changed" in w.statusBar().currentMessage().lower()


def test_cube_with_inactive_qualifier_does_not_ask(make_editor, tmp_path, monkeypatch):
    w = make_editor()
    clip = seed(w, tmp_path)
    w.edit(lambda: w.editor.update_clip(clip.id, grade=Grade(
        contrast=1.05, qualifier=QualifierSettings(enabled=True, luma_low=.5, luma_softness=0),
    )))
    w.select_clip(clip.id)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: pytest.fail("No active qualifier adjustment"))
    path = tmp_path / "global.cube"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **kw: (str(path), ""))
    assert w.export_grade_cube_lut() == path
