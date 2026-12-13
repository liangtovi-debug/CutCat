from dataclasses import FrozenInstanceError

import pytest

from lumen.movie_intent import MovieIntent, MovieIntentError, parse_movie_intent


@pytest.mark.parametrize('prompt,expected', [
    ('请帮我把这段素材剪成一个30秒的竖屏短视频，并自动生成字幕。', MovieIntent(30, 'portrait', True)),
    ('給我做一個１５秒的９：１６短影片，字幕不要。', MovieIntent(15, 'portrait', False)),
    ('生成半分钟横屏，带字幕', MovieIntent(30, 'landscape', True)),
    ('剪一段一分钟二十秒的短视频，原画幅，不加字幕', MovieIntent(80, 'keep', False)),
    ('幫我剪一分半的橫版影片，無需字幕', MovieIntent(90, 'landscape', False)),
    ('剪輯一百二十秒，保持原始画幅', MovieIntent(120, 'keep', False)),
    ('一秒', MovieIntent(1, 'keep', False)),
    ('大约两分钟的竖屏视频', MovieIntent(120, 'portrait', False)),
    ('三十秒', MovieIntent(30, 'keep', False)),
    ('剪成短视频吧', MovieIntent()),
    ('竖版', MovieIntent(30, 'portrait', False)),
    ('自动字幕', MovieIntent(30, 'keep', True)),
    ('不要自动添加字幕', MovieIntent()),
    ('剪 30 秒，再生成自动字幕', MovieIntent(30, 'keep', True)),
    ('Make a 15-second video, vertical, with captions.', MovieIntent(15, 'portrait', True)),
    ('Please cut this clip into a 60 seconds landscape video without subtitles.', MovieIntent(60, 'landscape', False)),
    ('Cut a 1 minute 20 sec clip. Keep the original aspect ratio.', MovieIntent(80, 'keep', False)),
    ('Make a short video with captions off.', MovieIntent()),
    ("Make a 0.5 minute 16:9 video. Don't add subtitles.", MovieIntent(30, 'landscape', False)),
    ('Make a short video with auto-captions.', MovieIntent(30, 'keep', True)),
], ids=[f'supported-{n:02d}' for n in range(20)])
def test_parse_supported_prompts(prompt, expected):
    assert parse_movie_intent(prompt) == expected


@pytest.mark.parametrize('prompt,code', [
    (' ', 'empty'), ('。。。', 'empty'), ('字' * 401, 'too_long'),
    ('请', 'unrecognized'), ('nice weather', 'unrecognized'),
    ('0秒', 'invalid_duration'), ('3601秒', 'invalid_duration'), ('2.1秒', 'invalid_duration'),
    ('1分60秒', 'invalid_duration'), ('61分钟 横屏', 'invalid_duration'),
    ('15秒或者30秒', 'conflicting_duration'), ('横屏和竖屏', 'conflicting_orientation'),
    ('保留原比例并改9:16', 'conflicting_orientation'),
    ('要字幕，不要字幕', 'conflicting_captions'),
    ('15秒竖屏，帮我加音乐', 'unsupported'), ('30秒，卡点并加节奏转场', 'unsupported'),
    ('Create a 15s video with automatic highlight selection', 'unsupported'),
    ('Cut the last 30s and do not crop the person', 'unsupported'),
    ('AI剪成30秒竖屏，选高潮，不要字幕', 'unsupported'),
    ('十五到三十秒的短视频', 'unsupported'), ('用 00:10-00:20 的片段做30秒竖屏', 'unsupported'),
    ('15秒带字幕\u202e', 'unsupported'),
    ('Cut at 30 seconds', 'unsupported'), ('Make a clip from 30 seconds', 'unsupported'),
    ('剪辑竖屏视频，并去除字幕', 'unsupported'), ('Make a video and remove subtitles', 'unsupported'),
], ids=[f'rejected-{n:02d}' for n in range(26)])
def test_reject_conflicts_and_unsupported_instead_of_silently_ignoring(prompt, code):
    with pytest.raises(MovieIntentError) as failure:
        parse_movie_intent(prompt)
    assert failure.value.code == code and str(failure.value) == code


def test_immutable_result():
    with pytest.raises(FrozenInstanceError):
        parse_movie_intent('1秒').seconds = 2

