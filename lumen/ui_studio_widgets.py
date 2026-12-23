"""CutCat Studio 2.2 modern cinema UI components.

Drop-in Qt widgets designed to match the Studio 2.1/2.2 mockups while preserving
full Qt signal, accessibility, i18n, and automated test compatibility:
- ToggleSwitch: rounded pill switch subclassing i18n_widgets.QCheckBox
- AdaptiveStackedWidget: QStackedWidget sized strictly to its active page
- CollapsibleDrawer: clean single-line collapsible section for advanced tools
- SmartAudioCard: 2-line icon+subtitle studio card with active teal check state
"""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from .i18n_widgets import QCheckBox, QPushButton


class ToggleSwitch(QCheckBox):
    """Modern rounded pill toggle switch; 100% API-compatible with QCheckBox."""

    def __init__(self, text='', parent=None, *, switch_on_right: bool = False):
        super().__init__(text, parent)
        self._switch_on_right = bool(switch_on_right)
        self._track_w = 34
        self._track_h = 18
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding if switch_on_right else QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Fixed,
        )

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        txt = self.text()
        txt_w = fm.horizontalAdvance(txt) + (10 if txt else 0)
        return QSize(self._track_w + txt_w + 6, max(24, fm.height() + 6))

    def minimumSizeHint(self) -> QSize:
        return QSize(self._track_w + 16, 22)

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self.rect()
        checked = self.isChecked()
        enabled = self.isEnabled()
        hovered = self.underMouse()

        tw, th = self._track_w, self._track_h
        ty = (r.height() - th) / 2.0
        if self._switch_on_right:
            tx = r.width() - tw - 2.0
            text_rect = QRectF(0.0, 0.0, max(0.0, tx - 8.0), float(r.height()))
        else:
            tx = 1.0
            text_rect = QRectF(tx + tw + 9.0, 0.0, max(0.0, r.width() - (tx + tw + 10.0)), float(r.height()))

        # Track pill
        if not enabled:
            track_col = QColor('#1E2230') if not checked else QColor('#3A3163')
            border_col = QColor('#252A38')
        elif checked:
            track_col = QColor('#8B6FFF' if hovered else '#7C5CFF')
            border_col = QColor('#9E86FF')
        else:
            track_col = QColor('#262C3D' if hovered else '#1D2230')
            border_col = QColor('#3C455E' if hovered else '#2B3144')

        track_rect = QRectF(tx, ty, tw, th)
        p.setBrush(track_col)
        p.setPen(QPen(border_col, 1.0))
        p.drawRoundedRect(track_rect, th / 2.0, th / 2.0)

        # Thumb circle
        knob_d = th - 4.0
        kx = (tx + tw - knob_d - 2.0) if checked else (tx + 2.0)
        ky = ty + 2.0
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#FFFFFF' if enabled else '#8A90A6'))
        p.drawEllipse(QRectF(kx, ky, knob_d, knob_d))

        # Label text
        txt = self.text()
        if txt and text_rect.width() > 4:
            p.setFont(self.font())
            p.setPen(QColor('#E8EBF5' if enabled else '#646A80'))
            elided = QFontMetrics(self.font()).elidedText(
                txt, Qt.TextElideMode.ElideRight, int(text_rect.width())
            )
            p.drawText(text_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)
        p.end()


class AdaptiveStackedWidget(QStackedWidget):
    """QStackedWidget whose vertical size follows ONLY its active page (zero blank voids)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        self.currentChanged.connect(self._on_page_changed)

    def _on_page_changed(self, _index: int) -> None:
        self.updateGeometry()
        parent = self.parentWidget()
        if parent is not None and parent.layout() is not None:
            parent.layout().invalidate()

    def sizeHint(self) -> QSize:
        cur = self.currentWidget()
        if cur is not None:
            return cur.sizeHint()
        return super().sizeHint()

    def minimumSizeHint(self) -> QSize:
        cur = self.currentWidget()
        if cur is not None:
            hint = cur.minimumSizeHint()
            return QSize(min(hint.width(), 160), hint.height())
        return super().minimumSizeHint()


class CollapsibleDrawer(QWidget):
    """Sleek single-line collapsible section for keeping secondary tools off the main canvas."""

    def __init__(self, title='', parent=None, *, expanded: bool = False):
        super().__init__(parent)
        self.setObjectName('studioDrawer')
        self._expanded = bool(expanded)
        self._base_title = title

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 4, 0, 0)
        root.setSpacing(4)

        self.header_button = QPushButton()
        self.header_button.setObjectName('studioDrawerHeader')
        self.header_button.setProperty('compactTopBar', True)
        self.header_button.setCheckable(True)
        self.header_button.setChecked(self._expanded)
        self.header_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header_button.setMinimumWidth(0)
        self.header_button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.header_button.setFixedHeight(28)
        self.header_button.toggled.connect(self.set_expanded)
        root.addWidget(self.header_button)

        self.body = QFrame(self)
        self.body.setObjectName('studioDrawerBody')
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(2, 4, 2, 2)
        self.body_layout.setSpacing(5)
        self.body.setVisible(self._expanded)
        root.addWidget(self.body)

        self._sync_header_text()
        from .i18n import locale_events
        locale_events.changed.connect(self._sync_header_text)

    def _sync_header_text(self, *_):
        glyph = '▾' if self._expanded else '▸'
        label = self._base_title.render() if hasattr(self._base_title, 'render') else str(self._base_title)
        self.header_button.setText(self._base_title)
        self.header_button.setToolTip(self._base_title)
        from PySide6.QtWidgets import QPushButton as _BasePushButton
        _BasePushButton.setText(self.header_button, f'{glyph}  {label}')

    def set_title(self, title) -> None:
        self._base_title = title
        self._sync_header_text()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        flag = bool(expanded)
        self._expanded = flag
        if self.header_button.isChecked() != flag:
            self.header_button.blockSignals(True)
            self.header_button.setChecked(flag)
            self.header_button.blockSignals(False)
        self.body.setVisible(flag)
        self._sync_header_text()
        self.updateGeometry()

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)


class SmartAudioCard(QPushButton):
    """Studio 2.2 two-line icon+subtitle audio action card (Screen B 2x2 grid)."""

    def __init__(self, title='', subtitle='', icon: QIcon | None = None, parent=None, *, checkable: bool = False):
        super().__init__('', parent)
        self._card_title = title
        self._card_subtitle = subtitle
        self._card_icon = icon or QIcon()
        self.setObjectName('smartAudioCard')
        self.setProperty('compactTopBar', True)
        self.setCheckable(checkable)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(52)
        self.setMaximumHeight(56)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        from .i18n import locale_events
        locale_events.changed.connect(self.update)

    def set_card_labels(self, title, subtitle='') -> None:
        self._card_title = title
        self._card_subtitle = subtitle
        self.setAccessibleName(f'{title} {subtitle}'.strip())
        self.update()

    def set_card_icon(self, icon: QIcon) -> None:
        self._card_icon = icon
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)
        enabled = self.isEnabled()
        checked = self.isChecked()
        hovered = self.underMouse() and enabled

        if not enabled:
            bg, border = QColor('#12141C'), QColor('#1E222E')
        elif checked:
            bg, border = QColor('#102629'), QColor('#2DD4BF')
        elif hovered:
            bg, border = QColor('#1D2130'), QColor('#3D4660')
        else:
            bg, border = QColor('#151822'), QColor('#232836')

        p.setBrush(bg)
        p.setPen(QPen(border, 1.4 if checked else 1.0))
        p.drawRoundedRect(r, 8.0, 8.0)

        if not enabled:
            p.setOpacity(0.42)

        # Left icon badge
        icon_rect = QRect(int(r.left() + 8), int(r.center().y() - 12), 24, 24)
        if not self._card_icon.isNull():
            self._card_icon.paint(p, icon_rect)

        # Text block
        right_pad = 22 if checked else 8
        tx = int(icon_rect.right() + 8)
        tw = max(10, int(r.right() - tx - right_pad))

        tfont = QFont(self.font())
        tfont.setPointSizeF(8.5)
        tfont.setWeight(QFont.Weight.DemiBold)
        p.setFont(tfont)
        tfm = QFontMetrics(tfont)
        raw_title = self._card_title.render() if hasattr(self._card_title, 'render') else str(self._card_title)
        title_str = tfm.elidedText(raw_title, Qt.TextElideMode.ElideRight, tw)
        sub_str = self._card_subtitle.render() if hasattr(self._card_subtitle, 'render') else str(self._card_subtitle or '')

        if sub_str:
            p.setPen(QColor('#F0F2FA' if not checked else '#D7FFF7'))
            p.drawText(QRect(tx, int(r.top() + 8), tw, 18), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title_str)
            sfont = QFont(self.font())
            sfont.setPointSizeF(7.5)
            p.setFont(sfont)
            sfm = QFontMetrics(sfont)
            p.setPen(QColor('#7F87A0' if not checked else '#6DE6D4'))
            p.drawText(QRect(tx, int(r.top() + 27), tw, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       sfm.elidedText(sub_str, Qt.TextElideMode.ElideRight, tw))
        else:
            p.setPen(QColor('#ECEEF5'))
            p.drawText(QRect(tx, int(r.top()), tw, int(r.height())), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title_str)

        # Active teal check indicator on top-right
        if checked and enabled:
            cx, cy = r.right() - 12.0, r.center().y()
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor('#2DD4BF'))
            p.drawEllipse(QPointF(cx, cy), 6.5, 6.5)
            p.setPen(QPen(QColor('#091316'), 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawPolyline([QPointF(cx - 2.8, cy + 0.1), QPointF(cx - 0.6, cy + 2.3), QPointF(cx + 3.0, cy - 2.2)])
        p.end()
