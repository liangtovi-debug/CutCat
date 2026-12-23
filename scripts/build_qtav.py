"""Build the small Windows monitor bridge against the Qt 6.8.3 FFmpeg ABI.

Only headers are used from the pinned upstream source archive. The import
libraries describe symbols already shipped with PySide6. No second FFmpeg
runtime is copied into the application. No network access at build time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'native/qtav_reader.c'
ARCHIVE = 'ffmpeg-7.1.1.tar.xz'
SHA256 = '733984395e0dbbe5c046abda2dc49a5544e7e0e1e2366bba849222ae9e3a03b1'
DLL = 'cutcat_qtav.dll'
LIBS = {
    'avutil-59': '''avutil_version av_mallocz av_free av_dict_set av_dict_free
        av_frame_alloc av_frame_free av_frame_clone av_frame_unref av_frame_get_plane_buffer av_frame_is_writable
        av_frame_get_side_data av_buffer_ref av_buffer_unref av_gettime_relative av_hwdevice_ctx_create av_hwframe_transfer_data''',
    'avcodec-61': '''avcodec_version avcodec_free_context avcodec_find_decoder
        avcodec_alloc_context3 avcodec_parameters_to_context avcodec_open2 avcodec_send_packet
        avcodec_receive_frame avcodec_flush_buffers av_packet_side_data_get
        av_packet_alloc av_packet_free av_packet_unref''',
    'avformat-61': '''avformat_version av_find_input_format avformat_alloc_context
        avformat_open_input avformat_find_stream_info avformat_close_input av_seek_frame av_read_frame''',
}


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def build(zig, archive, output):
    if sys.platform!='win32' or sys.maxsize!=2**63-1:
        raise ValueError('qtav targets Windows x64')
    if sha(archive)!=SHA256:
        raise ValueError('Unexpected FFmpeg header archive')
    if subprocess.check_output([zig,'version'],text=True).strip()!='0.13.0':
        raise ValueError('Expected Zig 0.13.0')
    output.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as td:
        temp=Path(td)
        include=temp/'ffmpeg-7.1.1'
        with tarfile.open(archive) as t:
            headers=[member for member in t if member.isfile() and member.name.endswith('.h')
                     and member.name.startswith(('ffmpeg-7.1.1/libavcodec/','ffmpeg-7.1.1/libavutil/',
                                                 'ffmpeg-7.1.1/libavformat/'))]
            t.extractall(temp,members=headers,filter='data')
        (include/'libavutil/avconfig.h').write_text(
            '#define AV_HAVE_BIGENDIAN 0\n#define AV_HAVE_FAST_UNALIGNED 1\n',encoding='ascii')
        imports=[]
        for base,names in LIBS.items():
            definition=temp/(base+'.def')
            definition.write_text('LIBRARY '+base+'.dll\nEXPORTS\n'+'\n'.join(names.split())+'\n',encoding='ascii')
            lib=temp/(base+'.lib')
            subprocess.run([zig,'dlltool','-m','i386:x86-64','-d',definition,'-l',lib],check=True)
            imports.append(lib)
        target=temp/DLL
        subprocess.run([zig,'cc','-target','x86_64-windows-gnu','-shared','-O2','-s','-Wall',
                        '-Werror','-I',include,SOURCE,*imports,'-o',target],cwd=temp,check=True)
        receipt = {'format':3,'source':sha(SOURCE),'dll':sha(target),'headers':SHA256}
        target.replace(output/DLL)
        (output/'qtav.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='ascii')
    return receipt


def bundle_args(staging,platform_name,environment):
    """Compile in isolated staging, using explicitly provisioned build inputs."""
    zig=environment.get('CUTCAT_QTAV_ZIG')
    archive=environment.get('CUTCAT_QTAV_HEADERS')
    if not zig and not archive:
        return []
    if not zig or not archive or platform_name!='win32':
        raise ValueError('Set both Windows QtAV build inputs')
    build(Path(zig).resolve(strict=True),Path(archive).resolve(strict=True),staging)
    return [arg for name in (DLL,'qtav.json') for arg in
            ('--add-data',str(staging/name)+';lumen/qtav')]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zig',type=Path,required=True)
    parser.add_argument('--headers',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'build/qtav')
    args=parser.parse_args()
    print(build(args.zig.resolve(),args.headers.resolve(),args.output.resolve()))


if __name__=='__main__':
    main()
