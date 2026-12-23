"""Native 4:2:0 planes, inverse display rotation and final-raster GL readback."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import gc

import numpy as np
import pytest

from lumen import media_process
from lumen.color_media import source_rgb_filters
from lumen.color_source import source_color_from_stream
from lumen.gpu_layers import MonitorGPU
from lumen.gpu_picture import ImageFrame, NativePicture
from lumen.media import ffmpeg_binary
from lumen.clip_mask import ClipMask
from lumen.clip_transform import ClipTransform


def _picture(y, u, v, fmt='yuv420p', transfer='bt709', matrix='bt709', rotation=0, full=False):
    h, w = y.shape
    raw = np.empty((h*3//2, w), dtype='<u2' if fmt in ('p010le', 'yuv420p10le') else 'u1')
    raw[:h] = y
    if fmt in ('nv12', 'p010le'):
        raw[h:, ::2] = u
        raw[h:, 1::2] = v
        if fmt == 'p010le':
            raw <<= 6
    else:
        raw[h:].reshape(2, h//2, w//2)[:] = np.array([u, v])
    raw.setflags(write=False)
    return NativePicture(w, h, raw, fmt, transfer, matrix, rotation, full)


def _solid(value, fmt='yuv420p', width=66, height=42):
    return _picture(np.full((height, width), value), np.full((height//2, width//2), 128),
                    np.full((height//2, width//2), 128), fmt)


def _layer(pixels, opacity=1., transform=None, mask=None, transparent=False):
    return pixels, transform or ClipTransform(), opacity, mask or ClipMask(), transparent


def _padded(picture):
    h, w = picture.height, picture.width
    if picture.interleaved:
        arrays = (picture.pixels[:h], picture.pixels[h:])
    else:
        arrays = (picture.pixels[:h], *picture.pixels[h:].reshape(2,h//2,w//2))
    result = []
    for index, array in enumerate(arrays):
        backing = np.full((len(array), array.shape[1]+2*(index+1)), 17, dtype=array.dtype)
        view = backing[:, :array.shape[1]]
        view[:] = array
        view.setflags(write=False)
        result.append(view)
    return replace(picture, pixels=tuple(result))


def test_readonly_slice_validation_includes_stride_and_backing_owner():
    packed = _solid(129, 'nv12')
    padded = _padded(packed)
    assert NativePicture.supports_plane_views
    y, uv = padded.pixels
    for unsafe in ((y,), (y,uv.copy()), (y,uv[::-1]), (y[:,::-1],uv), (y[:,:-1],uv)):
        with pytest.raises(ValueError):
            replace(padded, pixels=unsafe)


@pytest.mark.parametrize('fmt', ['yuv420p', 'nv12', 'yuv420p10le', 'p010le'])
@pytest.mark.parametrize('full', [True, False])
def test_native_codes_and_ranges(fmt, full):
    high = fmt in ('yuv420p10le', 'p010le')
    factor = 4 if high else 1
    packed = 64 if fmt == 'p010le' else 1
    low = 0 if full else factor*16
    high_code = (1023 if high else 255) if full else factor*235
    pixels = np.zeros((12, 10), dtype='<u2' if high else 'u1')
    picture = NativePicture(10, 8, pixels.tobytes(), fmt, rotation=-90, full_range=full)
    assert picture.rotation == 270 and picture.display_size == (8, 10)
    assert picture.interleaved == (fmt in ('nv12', 'p010le'))
    assert picture.pixels.shape == (12, 10)
    maximum = 65535 if high else 255
    gain, black, c_gain, bias = picture.range_coefficients()
    assert low * packed / maximum * gain + black == pytest.approx(0.)
    assert high_code * packed / maximum * gain + black == pytest.approx(1.)
    assert 128 * factor * packed / maximum * c_gain + bias == pytest.approx(0.)


@pytest.mark.parametrize('change', [
    dict(width=65), dict(height=0), dict(rotation=30), dict(rotation=True), dict(full_range='tv'),
    dict(format='yuv422p'), dict(format='p010le'), dict(matrix='unknown'), dict(transfer='linear'),
    dict(pixels=np.zeros((63, 65), np.uint8)), dict(pixels=np.zeros((63, 132), np.uint8)[:, ::2]),
    dict(pixels=np.zeros((63, 66), np.float32)), dict(pixels=b'incomplete'),
])
def test_invalid_native_layout_is_rejected_before_gl(change):
    with pytest.raises(ValueError):
        replace(_solid(16), **change)


def _reference(picture):
    p = picture
    info = source_color_from_stream(dict(pix_fmt=p.format, color_space=p.matrix, color_transfer=p.transfer,
        color_primaries='bt2020' if p.matrix == 'bt2020nc' else 'bt709',
        color_range='pc' if p.full_range else 'tv'))
    graph = ','.join(source_rgb_filters('unused', 10, ValueError, info))
    command = [ffmpeg_binary(), '-v', 'error', '-nostdin', '-threads', '1', '-filter_threads', '1',
               '-f', 'rawvideo', '-s', f'{p.width}x{p.height}', '-pix_fmt', p.format,
               '-color_trc', p.transfer, '-colorspace', p.matrix, '-color_primaries', info.color_primaries,
               '-color_range', info.color_range, '-i', 'pipe:0', '-vf', graph, '-frames:v', '1',
               '-threads:v', '1', '-pix_fmt', 'rgb48le', '-f', 'rawvideo', 'pipe:1']
    raw = media_process.run(command, input=p.pixels.tobytes(), capture_output=True,
                            check=True, timeout=15).stdout
    return np.rint(np.frombuffer(raw, '<u2').reshape(p.height, p.width, 3)/257.)


def _chart(transfer, matrix, high, full):
    colors = np.random.default_rng(27).random((8, 8, 3))
    colors[0] = np.stack([np.arange(8)/7]*3, axis=1)
    colors[1] = [[1,0,0],[0,1,0],[0,0,1],[1,1,0],[1,0,1],[0,1,1],[.15,.5,.7],[.05,.9,.5]]
    kr, kb = (.2126,.0722) if matrix == 'bt709' else (.2627,.0593)
    y = colors @ np.array([kr,1-kr-kb,kb])
    u = (colors[..., 2]-y)/(2*(1-kb))
    v = (colors[..., 0]-y)/(2*(1-kr))
    step = 4 if high else 1
    maximum = 1023 if high else 255
    def tile(data, block, scale, offset):
        codes = np.clip(np.rint(data*scale + offset), 0, maximum)
        return np.repeat(np.repeat(codes, block, axis=0), block, axis=1)
    y_plane = tile(y, 16, maximum if full else step*219, 0 if full else step*16)
    uv_planes = [tile(ch, 8, maximum if full else step*224, step*128) for ch in (u,v)]
    return tuple(_picture(y_plane, *uv_planes, fmt, transfer, matrix, full=full)
                 for fmt in (('yuv420p10le','p010le') if high else ('yuv420p','nv12')))


def _exercise(device):
    # Compare the whole picture, including chroma transitions across saturated
    # colors, not just neutral gray ramps or centers of the tiles.
    for trc, matrix, full in [('bt709','bt709',False), ('bt709','bt709',True),
                              ('bt709','bt2020nc',False), ('arib-std-b67','bt2020nc',False),
                              ('smpte2084','bt2020nc',False)]:
        for high in (False, True):
            planar, interleaved = _chart(trc, matrix, high, full)
            result = device.render([_layer(planar)])
            np.testing.assert_array_equal(result, device.render([_layer(interleaved)]))
            for picture in (planar, interleaved):
                padded = _padded(picture)
                np.testing.assert_array_equal(device.render([_layer(padded)]), result)
                uploads = device.video.uploads
                np.testing.assert_array_equal(device.render([_layer(padded)]), result)
                assert device.video.uploads == uploads
            np.testing.assert_allclose(result[..., :3], _reference(planar), rtol=0, atol=1)
    # Odd chroma row widths exercise GL_UNPACK_ALIGNMENT. The patterned
    # luma and both chroma axes distinguish rotation from flipping or packing.
    y, x = np.indices((42, 66))
    picture = _picture(30+x+y, 60+x[::2,::2], 125+y[::2,::2])
    plain = device.render([_layer(picture)])
    for turn in (90, -90, 180):
        rotated = device.render([_layer(replace(picture, rotation=turn))])
        np.testing.assert_allclose(rotated, np.rot90(plain, turn//90), rtol=0, atol=1)
    # Cache only immutable, owning arrays. Never reuse a stale mutable upload.
    first, second = _solid(16), _solid(235,'nv12')
    pair = [_layer(first), _layer(second, .5)]
    a = device.render(pair)
    prior = device.video.hits
    b = device.render(pair)
    assert device.video.hits == prior + 2
    np.testing.assert_array_equal(a, b)
    second.pixels.setflags(write=True)
    second.pixels[:second.height] = 16
    np.testing.assert_allclose(device.render(pair)[...,:3], 0., rtol=0, atol=1)
    second.pixels.setflags(write=False)
    np.testing.assert_allclose(device.render(pair)[...,:3], 0., rtol=0, atol=1)
    # Fit after rotation. Pixels in the bars must not repeat the edge color.
    source = _solid(235, 'nv12', width=32, height=16)
    bars = device.render([_layer(source)], canvas=(64, 64))
    assert bars[:16,:,:3].max() == bars[48:,:,:3].max() == 0
    assert bars[16:48,:,:3].min() == 255
    column = device.render([_layer(replace(source,rotation=90))], canvas=(64, 64))
    np.testing.assert_array_equal(column,np.rot90(bars))
    # Anti-correlated high frequency patterns collapse to solid white only
    # if the full-size composite is complete before the 4x reduction.
    image = np.indices((64, 128)).sum(axis=0) % 2
    base = _picture(16+image*219,np.full((32,64),128),np.full((32,64),128),'nv12')
    top = np.full((64,128,4),255,np.uint8)
    top[...,3] = 255*(1-image)
    mixed = [_layer(base), _layer(top)]
    output = device.render(mixed, canvas=(128,64), viewport=(32,16))
    assert output.shape == (16,32,4) and output.min()==255
    assert (device.fbo.width(),device.fbo.height())==(128,64)
    assert device.render(mixed).min()==255
    # Reverse layer order, animate and mask on the original project grid.
    top[..., :3] = [0, 0, 192]
    top[..., 3] = 255
    for shift in (-26, 26):
        layer = _layer(_solid(235, width=128, height=64), .5,
                       ClipTransform(x=shift, scale=.5, rotation=12),
                       ClipMask(shape='ellipse', feather=.08), True)
        composed = device.render([_layer(top), layer])
        np.testing.assert_allclose(composed[32, 64+shift], [128,128,224,255], atol=1)
        np.testing.assert_array_equal(composed[32, 64-shift], [0,0,192,255])
    np.testing.assert_array_equal(device.render([_layer(top)]),top)
    from lumen import gpu_layers
    from unittest.mock import patch
    base = _solid(129, width=128, height=64)
    for i, shape in enumerate(('none','rectangle','ellipse','star','heart','mirror','linear')):
        for inverted in (False, True):
            mask = ClipMask(shape=shape, center_x=.39, center_y=.64, width=.4, height=.38,
                            rotation=36, feather=.65, invert=inverted)
            pose = ClipTransform(x=9, y=-4, rotation=-25, scale=.46,
                                 mirror_x=bool(i%2), mirror_y=inverted)
            batch = [_layer(top), (*_layer(base, .81, pose, mask, True), i%3, None)]
            actual = device.render(batch)
            with patch.object(gpu_layers, '_scissor', return_value=(0,0,128,64)):
                expected = device.render(batch)
            np.testing.assert_array_equal(actual, expected)
    outside = ClipTransform(x=256)
    np.testing.assert_array_equal(device.render([_layer(top), _layer(base,1.,outside,transparent=True)]),top)
    assert device.render([_layer(top), _layer(base,1.,outside)])[..., :3].max()==0
    for viewport in ((129,64),(0,1),(1,True)):
        with pytest.raises(ValueError):
            device.render(mixed, viewport=viewport)
    _exercise_correction(device)
    _exercise_held_base(device)
    default = device.render(mixed, viewport=(32,16))
    assert type(default) is np.ndarray and not hasattr(default, 'qimage')
    first = device.render(mixed, viewport=(32,16), owned_image=True)
    assert isinstance(first, ImageFrame)
    assert np.frombuffer(first.qimage.constBits(),np.uint8).ctypes.data == first.ctypes.data
    np.testing.assert_array_equal(default,first)
    second = device.render([_layer(_solid(16, 'nv12', 32, 16))], owned_image=True)
    assert first.ctypes.data != second.ctypes.data
    assert not hasattr(first.copy(), 'qimage') and not hasattr(first[:, :4], 'qimage')
    return first.qimage, np.asarray(second)[:, 3:19], default


def _exercise_correction(device):
    import cv2
    native = _padded(_solid(110, 'nv12', 128, 64))
    stack = [_layer(native)]
    full = device.render(stack, viewport=(64,32))
    fbo = device.fbo
    display = device._resolves[0][2]
    previous = device.video.uploads
    small = device.render(stack, canvas=(32,16), analysis=True)
    analysis_fbo = device._analysis[0]
    assert small.shape == (16,32,4)
    assert device.fbo is fbo and device.size == (128,64) and device._resolves[0][2] is display
    np.testing.assert_array_equal(full, device.render(stack, viewport=(64,32)))
    np.testing.assert_array_equal(small, device.render(stack, canvas=(32,16), analysis=True))
    assert device._analysis[0] is analysis_fbo and analysis_fbo is not fbo
    assert previous == device.video.uploads
    with pytest.raises(ValueError):
        device.render(stack,canvas=(32,16),analysis=True,viewport=(16,8))
    # Vary both RGB and alpha across the field. Use non-integral ratios to
    # distinguish pixel-center sampling from an align-corners stretch.
    field = np.empty((7, 11, 4), np.float32)
    field[...,0] = np.linspace(-.9, .65, 11)
    field[...,1] = np.linspace(-.4, .9, 7)[:,None]
    field[...,2] = .09
    field[...,3] = np.linspace(.1, .85, 11)
    source = np.full((64,128,4),[43, 122, 183, 200],np.uint8)
    lut = np.repeat(np.arange(255,-1,-1,dtype=np.uint8)[:,None],4,axis=1)
    transformed = _layer(source,.72,ClipTransform(x=6,y=-3),transparent=True)
    image = device.render([(*transformed, 0, lut, field)])
    resized = cv2.resize(field,(128,64),interpolation=cv2.INTER_LINEAR)
    toned = np.clip((255-source[...,:3]) / 255 + resized[...,:3],0.,1.)
    expected = toned * (source[...,3:] * .72 * resized[...,3:])
    np.testing.assert_allclose(image[:61,6:,:3],expected[3:,:122],atol=1,rtol=0)
    assert image[:,:6,:3].max()==0
    masked = _layer(native,1.,mask=ClipMask(shape='ellipse',width=.6,height=.6),transparent=True)
    delta = np.full((4,8,4),[.2,-.2,.5,.65],np.float32)
    corrected = device.render([(*masked,0,None,delta)])
    center = np.clip(small[8,16,:3].astype(float)+delta[0,0,:3]*255,0,255)*.65
    np.testing.assert_allclose(corrected[32,64,:3],center,atol=1.25,rtol=0)
    assert not corrected[0,0,:3].any()
    # Restore the uncorrected program even within the same draw list.
    np.testing.assert_array_equal(device.render([(*masked,0,None,delta), _layer(native)]),
                                  device.render(stack))
    invalid = [field.astype(float),field[..., :3],field[:, ::-1],
               np.full_like(field,np.nan),np.full_like(field,1.1),np.full_like(field,-.1)]
    for bad in invalid:
        with pytest.raises(ValueError):
            device.render([(*masked,0,None,bad)])
    np.testing.assert_array_equal(device.render(stack,viewport=(64,32)),full)


def _exercise_held_base(device):
    _, base = _chart('arib-std-b67','bt2020nc',True,False)
    base = _padded(base)
    top = _solid(195, 'nv12', 128, 128)
    flags = {'canvas': (128,128), 'viewport': (64,64)}
    def scene(dx, source=base):
        return [_layer(source), _layer(top, .7,
                       ClipTransform(x=dx,y=5,scale=.29,rotation=17),
                       ClipMask(shape='ellipse',feather=.2),True)]
    left = device.render(scene(-31),**flags)
    right = device.render(scene(33),**flags)
    assert not np.array_equal(left,right)
    count = device.base_reuses
    for dx, keep, expected in [(-31,True,left),(33,True,right),(-31,False,left),(33,False,right)]:
        image = device.render(scene(dx), **flags, retain_base=keep)
        np.testing.assert_array_equal(image, expected)
    assert device.base_reuses == count+2
    # A changed object, analysis pass, LUT, opaque transform or large
    # upper picture invalidates reuse even if the video frame looks alike.
    count = device.base_reuses
    device.render(scene(-31), **flags, retain_base=True)
    np.testing.assert_array_equal(device.render(scene(33, replace(base)),**flags), right)
    device.render(scene(-31), **flags, retain_base=True)
    device.render([_layer(base)], canvas=(32,32), analysis=True)
    np.testing.assert_array_equal(device.render(scene(33),**flags),right)
    for layers in ([_layer(base),_layer(top, .5, transparent=True)],
                   [_layer(base),_layer(top, .7, ClipTransform(scale=.25),transparent=False)],
                   [(*_layer(base),0,np.full((256,4),10,np.uint8)),scene(33)[1]]):
        device.render(layers, **flags, retain_base=True)
        np.testing.assert_array_equal(device.render(scene(33),**flags),right)
    assert device.base_reuses == count


def test_qimage_backing_lifetime_does_not_depend_on_array_subclass():
    def holder():
        frame = ImageFrame.allocate(7, 3)
        frame[:] = [17, 49, 65, 231]
        assert frame.qimage.pixelColor(2, 1).getRgb() == (17,49,65,231)
        return np.asarray(frame)[1:, 2:]
    view = holder()
    gc.collect()
    assert not isinstance(view, ImageFrame)
    np.testing.assert_array_equal(view, np.full((2,5,4), [17,49,65,231], dtype=np.uint8))


def test_gpu_picture_native_composite_or_platform_fallback():
    """Use the Windows platform for the full test, including in headless CI."""
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    gpu = MonitorGPU()
    if not gpu.prepare_surface():
        assert gpu.disabled and gpu.device is None
        if app.platformName() == 'windows':
            pytest.skip('Native Qt OpenGL surface unavailable')
        return
    with ThreadPoolExecutor(1) as pool:
        try:
            if not pool.submit(gpu.ensure_device).result():
                pytest.skip('Hardware OpenGL unavailable')
            image, pixels, expected = pool.submit(_exercise, gpu.device).result()
        finally:
            pool.submit(gpu.close).result()
    app.processEvents()
    gc.collect()
    assert (image.width(), image.height()) == (32, 16)
    np.testing.assert_array_equal(np.frombuffer(image.constBits(),np.uint8).reshape(16,32,4),expected)
    np.testing.assert_array_equal(pixels, np.full((16,16,4), [0,0,0,255], dtype=np.uint8))
