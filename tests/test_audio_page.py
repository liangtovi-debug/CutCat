"""Pure parsing only: no network, Qt, codec or fixture media required."""
import socket

import pytest

from lumen.audio_page import media_candidates


PAGE = 'https://Studio.Example.com/shows/part/page.html?old=1#player'


def test_relative_paths_queries_entities_and_audio_first(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('A parser must not resolve or connect to any host')

    monkeypatch.setattr(socket, 'getaddrinfo', unexpected)
    monkeypatch.setattr(socket, 'create_connection', unexpected)
    html = """
        <VIDEO src="../opening.mp4#t=15"><SOURCE src="//CDN.example.com/v.webm"></VIDEO>
        <audio controls SRC="track.mp3?a=1&amp;b=2#t=4">
          <source src='/tracks/sound file.ogg' type='audio/ogg; codecs=opus'>
          <source src='../other?x=1&#38;y=2'>
        </audio>
        <meta property="OG:AUDIO:secure_url" content="https://audio.example.com:443/show.aac">
        <meta name="twitter:player:stream" content="/bonus.m4a?x=1&amp;amp;y=2">
        <meta property="og:video:url" content="/final.mp4">
    """
    assert media_candidates(html, PAGE) == [
        'https://studio.example.com/shows/part/track.mp3?a=1&b=2',
        'https://studio.example.com/tracks/sound%20file.ogg',
        'https://studio.example.com/shows/other?x=1&y=2',
        'https://audio.example.com/show.aac',
        'https://studio.example.com/bonus.m4a?x=1&amp;y=2',
        'https://studio.example.com/shows/opening.mp4',
    ]


def test_supported_metadata_only_and_no_script_iframe_or_picture_fallback():
    html = """
       <!-- <audio src="/comment"/> -->
       <script>let x='<video src="/code"/>';</script>
       <iframe src="https://embed.example.com/show"><audio src="/hidden"></audio></iframe>
       <template><template><audio src="/inactive"></audio></template></template>
       <textarea><video src="/text"></video></textarea>
       <noscript><video src="/other"></video></noscript>
       <picture><source src="/image.jpg"></picture>
       <source src="/outside.mp3">
       <a href="/unmarked.mp3">download</a>
       <base href="https://other.example.com/">
       <meta property="og:video:type" content="video/mp4">
       <meta property="og:audio:width" content="240">
       <meta name="twitter:player" content="https://embed.example.com/player">
       <meta property="og:video" content="/v1">
       <meta name="og:video:secure_url" content="/v2">
       <meta property="twitter:player:stream" content="/v3?token=abc+q%2F">
       <meta property="og:audio" content="a1">
       <meta property="og:audio:url" content="a2">
       <video><source src="/v4" type="video/mp4"></video>
    """
    assert media_candidates(html, PAGE) == [
        'https://studio.example.com/shows/part/a1', 'https://studio.example.com/shows/part/a2',
        'https://studio.example.com/v1', 'https://studio.example.com/v2',
        'https://studio.example.com/v3?token=abc+q%2F', 'https://studio.example.com/v4',
    ]


def test_more_than_six_video_tags_cannot_hide_late_audio_or_duplicates():
    html = ''.join(f'<video src="/{i}.mp4"></video>' for i in range(40))
    html += """
        <audio src="https://STUDIO.example.com:443/4.mp4#1"></audio>
        <audio><source src="/4.mp4#2"><source src="//cdn.example.com/track"></audio>
        <meta property="og:audio" content="https://cdn.example.com/track">
    """
    assert media_candidates(html, PAGE) == [
        'https://studio.example.com/4.mp4', 'https://cdn.example.com/track',
        *[f'https://studio.example.com/{i}.mp4' for i in range(4)]]


@pytest.mark.parametrize('link', [
    'http://studio.example.com/downgrade', 'http://cdn.example.com/video.mp4',
    'ftp://example.org/a', 'file:///a', 'data:audio/wav;base64,aaa', 'blob:https://example.org/a',
    'javascript&#58;alert(0)', 'javascript:alert(1)', 'ws://example.org/s',
    'https:bad', 'https:///bad', '//localhost/track', '//LOCALHOST./track',
    '//foo.localhost/track', '//example.local/track', '//printer.lan/track',
    '//example.home.arpa/track', '//fileserver/track', '//device.internal/track',
    '//user:secret@host.example/a', '//user&#64;host.example/a', '//user%40host.example/a',
    '//user:@host.example/a', '//:pass@host.example/a', '//@host.example/a',
    '//host.example:0/a', '//host.example:99999/a', '//host.example:443x/a',
    '//host.example:8000/a', '//host.example:/a', r'//host.example\@127.0.0.1/a',
    '///127.0.0.1/a', '//0.0.0.0/a', '//127.1/a', '//127.0.0.1./a', '//127.0.0.1/a',
    '//10.4.3.2/a', '//172.31.9.1/a', '//192.168.1.4/a', '//100.64.0.1/a',
    '//169.254.169.254/a', '//224.0.0.1/a', '//0x7f000001/a', '//2130706433/a',
    '//0177.0.0.1/a', '//0x7f.0x00.0x00.0x01/a', '//１２７。０。０。１/a',
    '//[::1]/a', '//[fe80::1%25zone]/a', '//[fe80::1]/a', '//[fd00::7]/a',
    '//[::ffff:127.0.0.1]/a', '//[::]/a', '//[ff02::1]/a', '//[2002:7f00:1::]/a',
    '//[::1/a', '//[2001:4860:4860::8888]x/a', '//bad..example/a', '//a b.example/a',
    'https://host.example/a&#13;xx', '//host.example/a&#10;xx', '#t=1', '',
    '/manifest.m3u8?token=1', '/list%2em3u8', '/video.mpd', '/embed.html', '/ads.js',
])
def test_unsafe_candidates_rejected_without_poisoning_next_link(link):
    html = f'<audio src="{link}"></audio><audio src="/ok.mp3"></audio>'
    assert media_candidates(html, PAGE) == ['https://studio.example.com/ok.mp3']


@pytest.mark.parametrize('origin', [
    'http://127.0.0.1:8765', 'http://localhost:7777', 'https://[::1]:4430',
    'http://192.168.0.10:8080', 'http://[fd00::1]:8080', 'https://media.internal',
])
def test_explicit_local_page_only_accepts_strict_relative_references(origin):
    html = f"""
        <audio src="../relative.mp3"></audio>
        <video><source src="/root.mp4"></video>
        <audio src="{origin}/absolute.mp3"></audio>
        <audio src="//{origin.split('://')[1]}/network-path.mp3"></audio>
        <audio src="http://localhost:7000/other-port.mp3"></audio>
        <audio src="//192.168.0.20/private.mp3"></audio>
        <audio src="https://public.example.org/leak.mp3"></audio>
    """
    assert media_candidates(html, origin + '/dir/index.html') == [
        origin + '/relative.mp3', origin + '/root.mp4']


def test_public_sites_can_use_relative_paths_and_standard_public_cdn():
    html = """
        <audio src="/media/猫.mp3"></audio>
        <audio src="//cdn.example.org/file?auth=a%2Bb&amp;z=1"></audio>
        <audio src="https://[2001:4860:4860::8888]/stream"></audio>
        <audio src="https://8.8.8.8/file"></audio>
        <source src="/orphan">
    """
    assert media_candidates(html, 'http://music.example.org:8000/listen') == [
        'http://music.example.org:8000/media/%E7%8C%AB.mp3',
        'http://cdn.example.org/file?auth=a%2Bb&z=1',
        'https://[2001:4860:4860::8888]/stream', 'https://8.8.8.8/file']


@pytest.mark.parametrize('page', [
    None, '', 'file:///page', '//example.org/path', 'https://name:pass@example.org/y',
    'https://[::1', 'https://169.254.169.254/page', 'https://0x7f000001/page',
    'https://127.1/page', 'https://bad.example:99999/x', 'https://example.org/\npage',
])
def test_invalid_base_has_no_candidates(page):
    assert media_candidates('<audio src="./track.mp3"></audio>', page) == []


def test_malformed_oversized_and_playlist_metadata_ignored():
    assert media_candidates(None, PAGE) == []
    assert media_candidates('<![unknown[><audio src="x">', PAGE) == []
    html = ('<audio src="' + 'x'*8193 + '"></audio>'
            '<video><source src="/signed" type="application/vnd.apple.mpegurl"></video>'
            '<audio src="/bad" type="text/html"></audio>'
            '<audio src="#" src="/shadow"></audio><audio src="/good"></audio>')
    assert media_candidates(html, PAGE) == ['https://studio.example.com/good']


def test_unsupported_marked_section_aborts_candidates_before_and_after():
    assert media_candidates('<audio src="/first"/><![unknown[><audio src="/last"/>', PAGE) == []
    assert media_candidates('<!DOCTYPE html><!-- <![mock[> --><audio src="/ok"/>', PAGE) == [
        'https://studio.example.com/ok']
    assert media_candidates('<script>const demo="<![unknown[>";</script><audio src="/ok"/>', PAGE) == [
        'https://studio.example.com/ok']
