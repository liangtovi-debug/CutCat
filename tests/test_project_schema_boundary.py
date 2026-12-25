"""A supported version with missing fields is not a future-version fixture."""
from copy import deepcopy

import pytest

from lumen.model import AUDIO_OVERLAP_VERSION, Clip, Editor, Media, Project
from project_schema_fixture import FUTURE_PROJECT_VERSION


def test_real_overlap_version_is_supported_and_higher_schema_rejected_first(tmp_path):
    media = Media('m', str(tmp_path / 'source.mp4'), 'Test', 10, 640, 360, True, True)
    editor = Editor(Project(media=[media], clips=[
        Clip('a', 'm', 0, 0, 20, 30), Clip('b', 'm', 0, 30, 70, 30)]))
    editor.add_audio_crossfade('a', 'b', 6)
    payload = editor.project.to_dict()
    assert payload['version'] == AUDIO_OVERLAP_VERSION == 48
    assert payload['audio_crossfades'][0]['mode'] == 'overlap'
    assert Project.from_dict(payload).to_dict() == payload
    damaged = deepcopy(payload)
    damaged['audio_crossfades'].clear()
    with pytest.raises(ValueError, match='^Unsupported project format or version$'):
        Project.from_dict(damaged)
    assert FUTURE_PROJECT_VERSION > AUDIO_OVERLAP_VERSION
    future = dict(payload, version=FUTURE_PROJECT_VERSION)
    # Neither complete overlap fields nor an error deeper in the reader
    # should affect rejection of a version the reader does not understand.
    for value in (future, dict(future, clips='invalid')):
        with pytest.raises(ValueError, match='^Unsupported project format or version$'):
            Project.from_dict(value)
