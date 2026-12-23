"""An output trim in linear Rec.2020, using OCIO's Rec.2100 display encodings."""
from dataclasses import dataclass
import math
import numpy as np

from .ocio_lut import ColorConfig, Transform, transform_rgb
from .render_command import _filter_filename


@dataclass(frozen=True)
class HDRGrade:
    exposure: float = 0.
    saturation: float = 1.
    caption_white_nits: float | None = None

    def __post_init__(self):
        for v, low, high in ((self.exposure, -3, 3), (self.saturation, 0, 2)):
            if type(v) not in (int,float) or not math.isfinite(v) or not low <= v <= high:
                raise ValueError('Invalid HDR exposure or saturation.')
        white = self.caption_white_nits
        if white is not None and (type(white) not in (int, float) or not 80 <= white <= 400):
            raise ValueError('Choose a subtitle white level between 80 and 400 nits.')


def build_transform(grade, transfer):
    if not isinstance(grade,HDRGrade):
        raise ValueError('Invalid HDR exposure or saturation.')
    encoding = {'arib-std-b67':'Rec.2100-HLG - Display','smpte2084':'Rec.2100-PQ - Display'}[transfer]
    config = ColorConfig()
    decode = config.processor(Transform(encoding, 'Linear Rec.2020'))
    encode = config.processor(Transform('Linear Rec.2020', encoding))

    def apply(values):
        rgb = transform_rgb(decode, values)
        rgb *= 2.**grade.exposure
        if grade.saturation != 1:
            y = np.sum(rgb*np.array([.2627,.6780,.0593],np.float32),axis=-1,keepdims=True)
            rgb = y + grade.saturation * (rgb-y)
        return np.clip(transform_rgb(encode, np.maximum(rgb,0)),0,1)
    return apply


def output_filter(grade, transfer, folder, check):
    if isinstance(grade, HDRGrade) and grade.exposure == 0 and grade.saturation == 1:
        return ''
    check()
    apply = build_transform(grade, transfer)
    path = folder / 'hdr.cube'
    axis = np.linspace(0,1,65,dtype=np.float32)
    g,r = np.meshgrid(axis,axis,indexing='ij')
    block = np.stack((r,g,r),axis=-1)
    with path.open('x',encoding='ascii',newline='\n') as stream:
        stream.write('LUT_3D_SIZE 65\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
        for b in axis:
            check()
            block[:,:,2] = b
            values = apply(block)
            np.savetxt(stream,values.reshape(-1,3),fmt='%.9g')
    # Convert matrix and range explicitly, keeping the source transfer function.
    # RGB enters and leaves the LUT at high precision, without an SDR stage.
    return ('scale=in_color_matrix=bt2020:in_range=tv:out_range=pc,format=gbrp16le,'
            f'lut3d=file={_filter_filename(path)}:interp=tetrahedral,'
            'scale=out_color_matrix=bt2020:in_range=pc:out_range=tv,format=yuv420p10le,')
