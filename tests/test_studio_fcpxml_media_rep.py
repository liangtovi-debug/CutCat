
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

import pytest
from lumen.model import Clip, Media, Project
from lumen.timeline_interchange import export_timeline_interchange, format_fcpxml


def project(path):
    media = Media("id", str(path), "Fixture", 1, 640, 360, True, True)
    return Project(media=[media], clips=[Clip("clip", media.id, 0, 0, 0, 15)])


def extract(xml):
    root = ET.fromstring(xml)
    assert root.get("version") == "1.9"
    asset, = root.findall("./resources/asset")
    assert "src" not in asset.attrib
    rep, = asset.findall("media-rep")
    assert rep.get("kind") == "original-media"
    clip = root.find(".//asset-clip")
    assert clip.get("ref") == asset.get("id") and clip.get("duration") == "1/2s"
    uri = rep.get("src")
    parts = urlsplit(uri)
    assert (parts.scheme, parts.netloc, parts.fragment, parts.query) == ("file", "", "", "")
    return uri, unquote(parts.path)


@pytest.mark.parametrize(("path", "expected"), [
    (r"G:\素材\100% # 拍摄%23.mp4", "/G:/素材/100% # 拍摄%23.mp4"),
    ("G:/素材/100% # 拍摄%23.mp4", "/G:/素材/100% # 拍摄%23.mp4"),
    ("/Volumes/素材/100% # 拍摄%23.mp4", "/Volumes/素材/100% # 拍摄%23.mp4"),
])
def test_resource_uses_v19_media_rep_and_one_decode(path, expected):
    uri, decoded = extract(format_fcpxml(project(path)))
    assert uri.startswith("file:///") and "%25" in uri and "%23" in uri and "%2523" in uri
    assert decoded == expected


@pytest.mark.parametrize("path", ["clip.mp4", r"G:clip.mp4", "https://example.test/clip.mp4",
                                 r"\\example\share\clip.mp4", "//example/share/clip.mp4", "/tmp/bad\nclip.mp4"])
def test_rejects_nonlocal_or_nonabsolute_source(tmp_path, path):
    target = tmp_path / "draft.fcpxml"
    with pytest.raises(ValueError, match="absolute local source-media path"):
        export_timeline_interchange(project(path), target)
    assert list(tmp_path.iterdir()) == []


def test_round_trip_local_source_locator(tmp_path):
    source = tmp_path / "素材 100% #1.mp4"
    source.write_bytes(b"synthetic source; no decoder used")
    output = tmp_path / "draft.fcpxml"
    assert export_timeline_interchange(project(source), output) == output
    uri, decoded = extract(output.read_text(encoding="utf-8"))
    assert uri == source.as_uri()
    assert decoded.endswith("/素材 100% #1.mp4")
    assert source.read_bytes() == b"synthetic source; no decoder used"

