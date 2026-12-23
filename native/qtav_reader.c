/* CutCat Windows monitor bridge. Uses only public FFmpeg 7.1 declarations.
 * Each reader is confined to one producer. Output frames carry their own
 * references so a consumer may release them after a seek or reader close.
 */
#include <stdint.h>
#include <string.h>
#include <errno.h>
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libavutil/display.h>
#include <libavutil/hwcontext.h>
#include <libavutil/time.h>

#define API __declspec(dllexport)
enum { BAD = -1, DEVICE = -2, STOPPED = -3, INVALID_FRAME = -4 };
enum { MAX_DOWNLOADS = 6, DOWNLOAD_BYTES = 72 * 1024 * 1024 };
typedef struct {
    AVFormatContext *fmt;
    AVCodecContext *decoder;
    AVFrame *frame;
    AVPacket *packet;
    AVFrame *downloads[MAX_DOWNLOADS];
    size_t retained;
    const int32_t *stop;
    int64_t deadline;
    int index, hardware, eof, rotation;
} Reader;
typedef struct {
    int64_t frames, duration;
    int32_t tn,td,an,ad,rn,rd,rotation;
} Info;
typedef struct {
    AVFrame *owner;
    uint8_t *planes[3];
    int64_t pts;
    int32_t strides[3];
    int32_t w,h,format,transfer,primaries,matrix,range;
} Picture;

static int stopped(void *opaque) {
    const Reader *r = opaque;
    return __atomic_load_n(r->stop, __ATOMIC_RELAXED) || av_gettime_relative() > r->deadline;
}

static enum AVPixelFormat hardware(AVCodecContext *ctx, const enum AVPixelFormat *choices) {
    (void)ctx;
    for (; *choices != AV_PIX_FMT_NONE; ++choices)
        if (*choices == AV_PIX_FMT_D3D11) return *choices;
    return AV_PIX_FMT_NONE;
}

API AVBufferRef *cc_device(void) {
    AVBufferRef *device=NULL;
    if (av_hwdevice_ctx_create(&device,AV_HWDEVICE_TYPE_D3D11VA,NULL,NULL,0)<0) return NULL;
    return device;
}

API void cc_unshare(AVBufferRef *device) { av_buffer_unref(&device); }

API void cc_cancel(int32_t *stop) {
    __atomic_store_n(stop,1,__ATOMIC_RELAXED);
}

API int cc_versions(void) {
    return avutil_version() == AV_VERSION_INT(59,39,100) &&
           avcodec_version() == AV_VERSION_INT(61,19,100) &&
           avformat_version() == AV_VERSION_INT(61,7,100) &&
           sizeof(void*) == 8 && sizeof(Picture) == 80 && sizeof(Info) == 48;
}

API void cc_release(AVFrame *frame) { av_frame_free(&frame); }

API void cc_close(Reader *r) {
    if (!r) return;
    for (int i = 0; i < MAX_DOWNLOADS; ++i)
        av_frame_free(&r->downloads[i]);
    av_packet_free(&r->packet);
    av_frame_free(&r->frame);
    avcodec_free_context(&r->decoder);
    avformat_close_input(&r->fmt);
    av_free(r);
}

static int rotation(const uint8_t *bytes, size_t count, int w, int h) {
    if (!bytes) return 0;
    if (count != 9*sizeof(int32_t)) return -1;
    int32_t m[9];
    memcpy(m,bytes,sizeof(m));
    if (m[2] || m[5] || m[8]!=(1<<30)) return -1;
    /* A MOV display matrix can translate rotated pixels back to the
       positive quadrant. Reject a free pan, shear or mirrored origin. */
    if ((m[6] || m[7]) && (m[6] != (m[0]<0?w*65536:m[3]<0?h*65536:0) ||
                           m[7] != (m[1]<0?w*65536:m[4]<0?h*65536:0))) return -1;
    if (!m[1] && !m[3] && m[0]==m[4]) {
        if (m[0]==65536) return 0;
        if (m[0]==-65536) return 180;
    }
    if (!m[0] && !m[4]) {
        if (m[1]==-65536 && m[3]==65536) return 90;
        if (m[1]==65536 && m[3]==-65536) return 270;
    }
    return -1;
}

API int cc_open(const char *path, AVBufferRef *device, int threads, const int32_t *stop,
                Reader **out, Info *info) {
    if (!cc_versions() || !path || !stop || !info || !out) return BAD;
    *out = NULL;
    Reader *r = av_mallocz(sizeof(Reader));
    if (!r) return BAD;
    r->stop=stop;
    r->deadline=av_gettime_relative()+12000000;
    r->index=-1;
    const int hw=(device!=NULL);
    r->hardware=hw;
    int error=BAD;
    AVDictionary *options=NULL, *limits[32]={0};
    const AVInputFormat *mov=av_find_input_format("mov");
    r->fmt=avformat_alloc_context();
    if (!r->fmt || !mov) goto failed;
    r->fmt->interrupt_callback=(AVIOInterruptCB){stopped,r};
    if (av_dict_set(&options,"protocol_whitelist","file",0)<0 ||
        av_dict_set(&options,"enable_drefs","0",0)<0 ||
        av_dict_set(&options,"max_streams","32",0)<0 ||
        av_dict_set(&options,"probesize","4194304",0)<0 ||
        av_dict_set(&options,"analyzeduration","500000",0)<0 ||
        avformat_open_input(&r->fmt,path,mov,&options)<0) goto failed;
    if (options || !r->fmt->nb_streams || r->fmt->nb_streams>32) goto failed;
    const unsigned count=r->fmt->nb_streams;
    int videos=0;
    for (unsigned i=0;i<count;++i) {
        const AVCodecParameters *p=r->fmt->streams[i]->codecpar;
        if (p->codec_type==AVMEDIA_TYPE_VIDEO) {
            if (++videos>1 || (p->codec_id!=AV_CODEC_ID_H264 && p->codec_id!=AV_CODEC_ID_HEVC)
                || p->width<2 || p->width>8192 || p->height<2 || p->height>8192
                || p->width*p->height>16777216) goto failed;
        }
        if (av_dict_set(&limits[i],"max_pixels","16777216",0)<0 ||
            av_dict_set(&limits[i],"threads","1",0)<0) goto failed;
    }
    if (videos!=1 || avformat_find_stream_info(r->fmt,limits)<0 ||
        r->fmt->nb_streams!=count || stopped(r)) goto failed;
    for (unsigned i=0;i<count;++i) av_dict_free(&limits[i]);
    for (unsigned i=0;i<r->fmt->nb_streams;++i) {
        AVStream *s=r->fmt->streams[i];
        if (s->codecpar->codec_type==AVMEDIA_TYPE_VIDEO) {
            if (r->index>=0 || (s->disposition&AV_DISPOSITION_ATTACHED_PIC)) goto failed;
            r->index=i;
        }
    }
    if (r->index<0) goto failed;
    AVStream *s=r->fmt->streams[r->index];
    AVCodecParameters *par=s->codecpar;
    if (s->start_time!=0 || s->nb_frames<=0 || s->duration<=0 ||
        (par->codec_id!=AV_CODEC_ID_H264 && par->codec_id!=AV_CODEC_ID_HEVC) ||
        (par->sample_aspect_ratio.num && par->sample_aspect_ratio.num!=par->sample_aspect_ratio.den) ||
        (s->sample_aspect_ratio.num && s->sample_aspect_ratio.num!=s->sample_aspect_ratio.den) ||
        par->width<=0 || par->height<=0 || par->width>8192 || par->height>8192 ||
        par->width*par->height>16777216 || ((par->width|par->height)&1) ||
        (par->format!=AV_PIX_FMT_YUV420P && par->format!=AV_PIX_FMT_YUVJ420P &&
         par->format!=AV_PIX_FMT_YUV420P10LE)) goto failed;
    const AVPacketSideData *sd=av_packet_side_data_get(par->coded_side_data,par->nb_coded_side_data,AV_PKT_DATA_DISPLAYMATRIX);
    r->rotation=sd?rotation(sd->data,sd->size,par->width,par->height):0;
    if (r->rotation<0) goto failed;
    *info=(Info){s->nb_frames,s->duration,s->time_base.num,s->time_base.den,
                 s->avg_frame_rate.num,s->avg_frame_rate.den,s->r_frame_rate.num,s->r_frame_rate.den,r->rotation};
    const AVCodec *codec=avcodec_find_decoder(par->codec_id);
    if (!codec) goto failed;
    r->decoder=avcodec_alloc_context3(codec);
    r->packet=av_packet_alloc();
    r->frame=av_frame_alloc();
    if (!r->decoder || !r->packet || !r->frame || avcodec_parameters_to_context(r->decoder,par)<0) goto failed;
    r->decoder->pkt_timebase=s->time_base;
    r->decoder->thread_count=hw?1:(threads>=1 && threads<=8 ? threads:3);
    r->decoder->max_pixels=16777216;
    r->decoder->err_recognition=AV_EF_EXPLODE;
    if (hw) {
        error=DEVICE;
        r->decoder->hw_device_ctx=av_buffer_ref(device);
        if (!r->decoder->hw_device_ctx) goto failed;
        r->decoder->get_format=hardware;
    }
    if (avcodec_open2(r->decoder,codec,NULL)<0 || stopped(r)) goto failed;
    *out=r;
    return 0;
failed:
    if (stopped(r)) error=STOPPED;
    av_dict_free(&options);
    for (unsigned i=0;i<32;++i) av_dict_free(&limits[i]);
    cc_close(r);
    return error;
}

API int cc_seek(Reader *r,int64_t timestamp) {
    r->deadline=av_gettime_relative()+12000000;
    av_frame_unref(r->frame);
    av_packet_unref(r->packet);
    if (av_seek_frame(r->fmt,r->index,timestamp,AVSEEK_FLAG_BACKWARD)<0) return BAD;
    avcodec_flush_buffers(r->decoder);
    r->eof=0;
    return stopped(r)?STOPPED:0;
}

static int next_frame(Reader *r) {
    while (!stopped(r)) {
        int code=avcodec_receive_frame(r->decoder,r->frame);
        if (code==0) return 0;
        if (code!=AVERROR(EAGAIN) || r->eof) return r->hardware?DEVICE:BAD;
        int ret;
        do {
            av_packet_unref(r->packet);
            ret=av_read_frame(r->fmt,r->packet);
        } while (ret>=0 && r->packet->stream_index!=r->index && !stopped(r));
        if (stopped(r)) return STOPPED;
        if (ret==AVERROR_EOF) {
            if (r->fmt->pb && r->fmt->pb->error<0 && r->fmt->pb->error!=AVERROR_EOF) return BAD;
            r->eof=1;
        } else if (ret<0 || (r->packet->flags & AV_PKT_FLAG_CORRUPT)) return BAD;
        ret=avcodec_send_packet(r->decoder,r->eof?NULL:r->packet);
        av_packet_unref(r->packet);
        if (ret<0) return r->hardware?DEVICE:BAD;
    }
    return STOPPED;
}

/* Retain a bounded set of software frames allocated by FFmpeg itself.
 * One caller owns this reader. An AVFrame clone remains on every exported
 * picture, including references held by a borrowed NumPy plane. Never
 * overwrite a buffer while such a consumer owns any of its planes. */
static int download_picture(Reader *r, const AVFrame *src, AVFrame **out) {
    if (src->format != AV_PIX_FMT_D3D11 || !src->hw_frames_ctx) return DEVICE;
    const AVHWFramesContext *ctx = (const AVHWFramesContext *)src->hw_frames_ctx->data;
    if (!ctx) return DEVICE;
    int free_slot = -1;
    for (int i = 0; i < MAX_DOWNLOADS; ++i) {
        AVFrame *slot = r->downloads[i];
        if (!slot) {
            free_slot = i;
            break;
        }
        if (slot->format != ctx->sw_format || slot->width != src->width ||
            slot->height != src->height || !av_frame_is_writable(slot)) continue;
        if (av_hwframe_transfer_data(slot,src,0) < 0) return DEVICE;
        *out = av_frame_clone(slot);
        return *out ? 0 : BAD;
    }
    AVFrame *cpu = av_frame_alloc();
    if (!cpu) return BAD;
    if (av_hwframe_transfer_data(cpu,src,0) < 0) {
        av_frame_free(&cpu);
        return DEVICE;
    }
    /* The transfer supplies a single allocation for NV12 or P010.
     * Other layouts and workloads with many live frames stay unpooled. */
    if (free_slot >= 0 && cpu->buf[0] && !cpu->buf[1] && !cpu->nb_extended_buf &&
        (cpu->format == AV_PIX_FMT_NV12 || cpu->format == AV_PIX_FMT_P010LE) &&
        cpu->buf[0]->size <= DOWNLOAD_BYTES - r->retained) {
        r->downloads[free_slot] = av_frame_clone(cpu);
        if (r->downloads[free_slot]) r->retained += cpu->buf[0]->size;
    }
    *out = cpu;
    return 0;
}

API int cc_read(Reader *r,int64_t target_pts, Picture *out) {
    *out=(Picture){0};
    r->deadline=av_gettime_relative()+12000000;
    av_frame_unref(r->frame);
    int result=next_frame(r);
    if (result<0 || stopped(r)) return result<0?result:STOPPED;
    AVFrame *frame=r->frame;
    if (frame->pts==AV_NOPTS_VALUE || frame->pts<0 || frame->decode_error_flags ||
        (frame->flags&(AV_FRAME_FLAG_CORRUPT|AV_FRAME_FLAG_INTERLACED)) ||
        (frame->sample_aspect_ratio.num && frame->sample_aspect_ratio.num!=frame->sample_aspect_ratio.den))
        return INVALID_FRAME;
    if (frame->width<=0 || frame->width>8192 || frame->height<=0 || frame->height>8192) return INVALID_FRAME;
    const AVFrameSideData *sd=av_frame_get_side_data(frame,AV_FRAME_DATA_DISPLAYMATRIX);
    if (sd && rotation(sd->data,sd->size,frame->width,frame->height)!=r->rotation) return INVALID_FRAME;
    out->pts=frame->pts;
    out->w=frame->width;out->h=frame->height;
    out->transfer=frame->color_trc; out->primaries=frame->color_primaries;
    out->matrix=frame->colorspace; out->range=frame->color_range;
    if (out->w<2 || out->w>8192 || out->h<2 || out->h>8192 || out->w*out->h>16777216 ||
        ((out->w|out->h)&1)) return INVALID_FRAME;
    if (frame->pts<target_pts) return 0; /* check PTS in caller before advancing */
    AVFrame *cpu;
    if (r->hardware) {
        int status = download_picture(r,frame,&cpu);
        if (status < 0) return status;
    } else {
        cpu=av_frame_clone(frame);
        if (!cpu) return BAD;
    }
    int semi=0,bytes=1;
    switch (cpu->format) {
        case AV_PIX_FMT_YUV420P: out->format=0;break;
        case AV_PIX_FMT_YUVJ420P: out->format=1;break;
        case AV_PIX_FMT_NV12: out->format=2;semi=1;break;
        case AV_PIX_FMT_YUV420P10LE: out->format=3;bytes=2;break;
        case AV_PIX_FMT_P010LE: out->format=4;semi=1;bytes=2;break;
        default: goto invalid;
    }
    if (cpu->width!=out->w || cpu->height!=out->h) goto invalid;
    for (int i=0;i<(semi?2:3);++i) {
        AVBufferRef *buffer=av_frame_get_plane_buffer(cpu,i);
        const int row=bytes*((i&&!semi)?out->w/2:out->w);
        const int rows=i?out->h/2:out->h;
        const int pitch=cpu->linesize[i];
        if (!buffer || !cpu->data[i] || pitch<row || pitch>1048576 ||
            pitch%(bytes*(semi&&i?2:1))) goto invalid;
        const uintptr_t start=(uintptr_t)cpu->data[i], base=(uintptr_t)buffer->data;
        const size_t size=(size_t)(rows-1)*pitch+row;
        if (start<base || size>buffer->size || start-base>buffer->size-size) goto invalid;
        out->planes[i]=cpu->data[i];
        out->strides[i]=pitch;
    }
    if (stopped(r)) {
        av_frame_free(&cpu);
        return STOPPED;
    }
    out->owner=cpu;
    return 0;
invalid:
    av_frame_free(&cpu);
    return INVALID_FRAME;
}
