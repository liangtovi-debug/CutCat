from threading import Event

import pytest
import numpy as np
from lumen.color import apply_grade
from lumen.model import Grade, Project, Clip, Media
from lumen import camera_luts
from test_lut_workflow import cube
from test_ui import app, window, populate


def test_camera_order_and_no_schema_drift(tmp_path):
    path = cube(tmp_path/'swap.cube',lambda r,g,b:(b,g,r))
    grade = Grade(lut_path=str(path),red_curve=[[0,0],[1,.5]])
    rgb = np.array([.8,.2,.4],np.float32)
    np.testing.assert_allclose(apply_grade(rgb, grade),[.4,.2,.4])
    grade.lut_before_grade = True
    np.testing.assert_allclose(apply_grade(rgb, grade),[.2,.2,.8])
    assert np.array_equal(apply_grade(rgb, grade, bypass=True),rgb)
    p = Project(media=[Media('m','src.mp4','clip',1,64,64)],clips=[Clip('v','m',0,0,0,30,grade=grade)])
    assert Project.from_dict(p.to_dict()).clips[0].grade.lut_before_grade
    grade.lut_before_grade = False
    assert 'lut_before_grade' not in p.to_dict()['clips'][0]['grade']


def test_pinned_catalog_rejects_bad_response_or_unknown_item(tmp_path, monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace
    item = camera_luts.CATALOG[0]
    assert len({i.filename for i in camera_luts.CATALOG})==11
    monkeypatch.setattr(camera_luts,'build_opener',lambda *a: SimpleNamespace(open=lambda *args,**kw:BytesIO(b'not a cube')))
    with pytest.raises(ValueError,match='checksum'):
        camera_luts.install(item,tmp_path,Event(),lambda _:None)
    assert not list(tmp_path.iterdir())


def test_import_does_not_replace_the_applied_look_or_builtins(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    populate(window,tmp_path)
    box=window.lut_library_choice
    count=box.count()
    before=window.project.to_dict()
    path=cube(tmp_path/'first.cube')
    monkeypatch.setattr(QFileDialog,'getExistingDirectory',lambda *a:str(tmp_path))
    window.import_lut_folder()
    window.import_lut_folder()
    assert box.count()==count+1 and window.project.to_dict()==before
    box.setCurrentIndex(box.findData(str(path)))
    assert window.selected_clip().grade.lut_path==str(path)
    window.undo()
    assert window.project.to_dict()==before
