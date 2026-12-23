"""Verified PNG and frame-pack overlays in the live preview resolution."""
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage, QPainter
import numpy as np

from .overlay_render import FrameImageCache, animation_frame, evaluate_overlay
from .sticker_assets import verify_sticker


class StickerStage:
    def __init__(self, project, width, height, cancel):
        self.width, self.height = width,height
        self.sx = width / project.width
        self.sy = height / project.height
        self.cache = FrameImageCache(max_bytes=32*1024*1024, cancel=cancel)
        self.layers = []
        assets = {}
        for overlay in sorted(project.overlays, key=lambda o:o.z_order):
            if not overlay.enabled:
                continue
            key = (overlay.asset_path, overlay.asset_sha256)
            if key not in assets:
                assets[key] = verify_sticker(*key, cancel=cancel)
            self.layers.append((overlay,assets[key]))

    def apply(self, frame, rgba, cancel):
        active = []
        for overlay,asset in self.layers:
            pose = evaluate_overlay(overlay,frame)
            if pose is not None and pose.opacity>0:
                active.append((asset,pose))
        if not active:
            return rgba
        # QImage, unlike QPixmap, can be painted safely in this worker.
        w,h = self.width,self.height
        canvas = QImage(rgba.data,w,h,w*4,QImage.Format.Format_RGBX8888).copy()
        painter = QPainter(canvas)
        try:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform,True)
            for asset,pose in active:
                if cancel.is_set():
                    raise InterruptedError
                index = animation_frame(asset,pose.local_frame)
                bitmap = self.cache.get(asset.frames[index],asset.frame_sha256[index])
                if bitmap.width()!=asset.width or bitmap.height()!=asset.height:
                    raise ValueError('Sticker dimensions changed')
                painter.setOpacity(pose.opacity)
                painter.drawImage(QRectF(pose.x*self.sx,pose.y*self.sy,
                    asset.width*pose.scale*self.sx,asset.height*pose.scale*self.sy),bitmap)
        finally:
            painter.end()
        return np.frombuffer(canvas.constBits(),np.uint8).reshape(h,w,4).copy()

    def close(self):
        self.layers.clear()
        self.cache = None
