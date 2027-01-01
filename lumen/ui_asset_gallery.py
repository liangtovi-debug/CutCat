"""Responsive, keyboard-navigable thumbnails shared by the three asset browsers."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QMimeData, QPersistentModelIndex, QPointF, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QAbstractItemView, QListWidget, QSizePolicy, QStyle, QStyledItemDelegate

from .i18n import tr

DETAIL = Qt.ItemDataRole.UserRole + 1
TITLE = Qt.ItemDataRole.UserRole + 2
ITEM_ENABLED = Qt.ItemDataRole.UserRole + 3


class _CardPainter(QStyledItemDelegate):
    def sizeHint(self, option, index):
        return self.parent().gridSize()

    def paint(self, p, option, index):
        view = self.parent()
        selected = bool(option.state & QStyle.StateFlag.State_Selected) and not view.action
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        focused = bool(option.state & QStyle.StateFlag.State_HasFocus)
        item_enabled = index.data(ITEM_ENABLED)
        enabled = view.isEnabled() and (item_enabled is not False)
        playing = view.playing_id and index.data(Qt.ItemDataRole.UserRole) == view.playing_id
        r = option.rect.adjusted(3, 3, -3, -3)
        p.save()
        p.setClipRect(r, Qt.ClipOperation.IntersectClip)
        p.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        if not enabled:
            p.setOpacity(.44)
        p.setBrush(QColor('#201C36' if selected else '#1C202C' if (hovered and enabled) else '#151822'))
        edge = '#2DD4BF' if playing else '#7C5CFF' if selected or (focused and enabled) else '#3A4158' if (hovered and enabled) else '#222634'
        p.setPen(QPen(QColor(edge), 1.8 if selected or (focused and enabled) else 1.0))
        p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 9, 9)
        font = option.font
        font.setPixelSize(view.label_size())
        p.setFont(font)
        fm = QFontMetrics(font)
        line = fm.height()
        title = index.data(TITLE) or index.data() or ''
        detail = index.data(DETAIL)
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if view.compact:
            bounds = QRect(r.x() + 7, r.center().y() - 17, 34, 34)
            if icon and not icon.isNull():
                icon.paint(p, bounds)
            text = r.adjusted(48, 0, -7, 0)
            text.setTop(r.center().y() - line)
            text.setHeight(line)
            self._label(p, text, title, fm, Qt.AlignmentFlag.AlignLeft)
            self._label(p, text.translated(0, line), detail or '', fm, Qt.AlignmentFlag.AlignLeft, '#b8b5d0')
        else:
            if view.sound:
                self._sound(p, r, icon, title, detail, playing, enabled, hovered, selected, focused, font, fm, line)
            else:
                text = QRect(r.left() + 5, r.bottom() - line - 4, r.width() - 10, line + 1)
                art = r.adjusted(4, 4, -4, 0)
                art.setBottom(text.top() - 3)
                if icon:
                    icon.paint(p, art)
                self._label(p, text, title, fm, Qt.AlignmentFlag.AlignHCenter)
                if enabled and not view.action and not view.no_plus and (hovered or selected or focused):
                    button = view.add_rect(option.rect).adjusted(2, 2, -2, -2)
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor('#8B6FFF' if hovered else '#7C5CFF'))
                    p.drawEllipse(button)
                    p.setPen(QPen(QColor('white'), 1.7, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                    c = button.center()
                    p.drawLine(c.x()-4, c.y(), c.x()+4, c.y())
                    p.drawLine(c.x(), c.y()-4, c.x(), c.y()+4)
        p.restore()

    @staticmethod
    def _label(p, rect, text, fm, alignment, color='#E6E9F2'):
        p.setPen(QColor(color))
        p.drawText(rect, alignment | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextSingleLine,
                   fm.elidedText(text, Qt.TextElideMode.ElideRight, max(1, rect.width())))

    @staticmethod
    def _sound(p, r, icon, title, duration, playing, enabled, hovered, selected, focused, font, fm, line):
        """Studio 2.2 Screen B wide 2-column sound waveform card."""
        p.save()
        # Upper waveform band: left play triangle + crisp waveform + top-right duration
        top_h = max(28, r.height() - line - 14)
        play_x, play_y = r.left() + 9, r.top() + top_h // 2 - 4
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor('#2DD4BF' if playing else '#D8DDF0'))
        if playing:
            p.drawRoundedRect(QRect(play_x, play_y, 8, 8), 2, 2)
        else:
            p.drawPolygon(QPolygonF([QPointF(play_x, play_y - 1), QPointF(play_x + 7, play_y + 4), QPointF(play_x, play_y + 9)]))
        small = p.font()
        small.setPixelSize(max(10, font.pixelSize() - 2))
        p.setFont(small)
        p.setPen(QColor('#8D94AD'))
        dur_w = QFontMetrics(small).horizontalAdvance(duration or '') + 4
        p.drawText(QRect(r.right() - dur_w - 7, r.top() + 5, dur_w, 14),
                   Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, duration or '')
        if icon:
            wave_rect = QRect(play_x + 13, r.top() + 8, max(20, r.width() - 32), max(18, top_h - 6))
            icon.paint(p, wave_rect)

        # Bottom row: left title + bottom-right circular violet + insert badge
        p.setFont(font)
        plus_sz = 20
        plus_r = QRect(r.right() - plus_sz - 7, r.bottom() - plus_sz - 5, plus_sz, plus_sz)
        title_rect = QRect(r.left() + 8, r.bottom() - line - 7, max(10, plus_r.left() - r.left() - 12), line + 2)
        p.setPen(QColor('#ECEEF5'))
        p.drawText(title_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextSingleLine,
                   fm.elidedText(title, Qt.TextElideMode.ElideRight, max(1, title_rect.width())))
        if enabled:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor('#8B6FFF' if (hovered or selected or focused) else '#4A3D8A'))
            p.drawEllipse(plus_r)
            p.setPen(QPen(QColor('#FFFFFF'), 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            c = plus_r.center()
            p.drawLine(c.x() - 3, c.y(), c.x() + 3, c.y())
            p.drawLine(c.x(), c.y() - 3, c.x(), c.y() + 3)
        p.restore()


class AssetGallery(QListWidget):
    """Keep Qt selection/accessibility and the existing item IDs, without a widget per tile."""
    addRequested = Signal()
    actionTriggered = Signal(str)

    def __init__(self, name, *, compact=False, sound=False, action=False, no_plus=False, min_cell_w=0, max_rows=0, max_cols=0, collapse_empty=False, outer_scroll=None):
        super().__init__()
        self.compact, self.sound, self.action, self.no_plus = compact, sound, action, no_plus
        self.collapse_empty = bool(collapse_empty)
        self._min_cell_w = int(min_cell_w)
        self._max_rows = int(max_rows)
        self._max_cols = int(max_cols)
        self._outer_scroll = outer_scroll
        self.playing_id = ''
        self._drag_mime: str = ''
        self._press = QPersistentModelIndex()
        self._action_press = QPersistentModelIndex()
        self.setObjectName(name)
        self.setProperty('assetGrid', True)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setViewMode(self.ViewMode.IconMode)
        self.setMovement(self.Movement.Static)
        self.setResizeMode(self.ResizeMode.Adjust)
        self.setWrapping(True)
        self.setUniformItemSizes(True)
        self.setMouseTracking(True)
        self.setSelectionRectVisible(False)
        if action:
            self.setSelectionMode(self.SelectionMode.NoSelection)
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setVerticalScrollMode(self.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setItemDelegate(_CardPainter(self))
        self.setSpacing(0)
        self.reflow()

    def enable_drag_mime(self, mime_type: str):
        """Allow dragging cards straight onto the timeline without breaking clicks or '+' badges."""
        self._drag_mime = str(mime_type or '')
        if self._drag_mime:
            self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)
            self.setDefaultDropAction(Qt.DropAction.CopyAction)
            self.setDragEnabled(True)

    def startDrag(self, supported_actions):
        if self._drag_mime and (supported_actions & Qt.DropAction.CopyAction):
            super().startDrag(Qt.DropAction.CopyAction)
            return
        super().startDrag(supported_actions)

    def mimeTypes(self):
        if self._drag_mime:
            return [self._drag_mime]
        return super().mimeTypes()

    def mimeData(self, items):
        if self._drag_mime and items:
            mime = QMimeData()
            val = items[0].data(Qt.ItemDataRole.UserRole)
            if val is not None and str(val):
                mime.setData(self._drag_mime, str(val).encode('utf-8'))
                return mime
        return super().mimeData(items)

    def label_size(self):
        return max(11 if self.action else 12, self.fontInfo().pixelSize() - (2 if self.action else 1))

    def reflow(self):
        if self.collapse_empty and not self.count():
            if self.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
                self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            if self.minimumHeight() != 0 or self.maximumHeight() != 0:
                self.setFixedHeight(0)
            return
        font = self.font()
        font.setPixelSize(self.label_size())
        fm = QFontMetrics(font)
        if self.compact:
            cell_h = max(56, 2 * fm.height() + 16)
        elif self.sound:
            cell_h = 54 + fm.height()
        elif self.action:
            cell_h = 46 + fm.height()
        else:
            cell_h = 68 + fm.height()
        base_w = self._min_cell_w or (150 if self.compact else 132 if self.sound else 74 if self.action else 88)
        cell_w = base_w + max(0, self.label_size() - 13) * 6
        width = max(1, self.maximumViewportSize().width())
        columns = max(1, width // cell_w)
        if self._max_cols:
            columns = min(columns, self._max_cols)
        limit = self._max_rows or (2 if (self.compact or self.action) else 3)
        if self._outer_scroll is not None:
            # Let the inspector own scrolling from the category buttons to
            # the effect editor, including the final partial row of cards.
            limit = max(1, self.count())
        # QListView reserves scrollbar space even when the last row fits.
        scrolling = self.count() > columns * limit
        policy = Qt.ScrollBarPolicy.ScrollBarAsNeeded if scrolling else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        if self.verticalScrollBarPolicy() != policy:
            self.setVerticalScrollBarPolicy(policy)
        if scrolling:
            width = max(1, width - self.verticalScrollBar().sizeHint().width())
            columns = max(1, width // cell_w)
            if self._max_cols:
                columns = min(columns, self._max_cols)
        rows = min(limit, max(1, (self.count() + columns - 1) // columns))
        size = QSize(max(1, (width - 2) // columns), cell_h)
        if self.gridSize() != size:
            self.setGridSize(size)
        height = rows * cell_h + 2 * self.frameWidth()
        if self.minimumHeight() != height or self.maximumHeight() != height:
            self.setFixedHeight(height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.reflow()

    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        area = self._outer_scroll
        if area is not None and self.currentIndex().isValid():
            cell = self.visualRect(self.currentIndex())
            center = self.viewport().mapTo(area.widget(), cell.center())
            area.ensureVisible(center.x(), center.y(), cell.width() // 2 + 1, cell.height() // 2 + 1)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange) and hasattr(self, 'compact'):
            self.reflow()

    def add_rect(self, cell):
        if self.sound:
            return QRect(cell.right() - 32, cell.bottom() - 30, 26, 26)
        return QRect(cell.right() - 28, cell.top() + 5, 24, 24)

    def _add_at(self, point):
        if self.compact or self.action or self.no_plus:
            return None
        index = self.indexAt(point)
        if index.isValid() and index.data(ITEM_ENABLED) is not False and self.add_rect(self.visualRect(index)).contains(point):
            return index
        return None

    def mousePressEvent(self, event):
        self._press = QPersistentModelIndex()
        self._action_press = QPersistentModelIndex()
        if event.button() == Qt.MouseButton.LeftButton:
            if self.action:
                index = self.indexAt(event.position().toPoint())
                if index.isValid() and index.data(ITEM_ENABLED) is not False:
                    self._action_press = QPersistentModelIndex(index)
                event.accept()
                return
            index = self._add_at(event.position().toPoint())
            if index is not None:
                self._press = QPersistentModelIndex(index)
                self.setCurrentIndex(index)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._action_press.isValid():
            index = self.indexAt(event.position().toPoint())
            fire = (event.button() == Qt.MouseButton.LeftButton and index.isValid()
                    and index == self._action_press and index.data(ITEM_ENABLED) is not False)
            key = str(index.data(Qt.ItemDataRole.UserRole) or '') if fire else ''
            self._action_press = QPersistentModelIndex()
            if fire and key:
                self.actionTriggered.emit(key)
            event.accept()
            return
        if self._press.isValid():
            index = self._add_at(event.position().toPoint())
            activate = index is not None and index == self._press and index == self.currentIndex()
            self._press = QPersistentModelIndex()
            if activate and event.button() == Qt.MouseButton.LeftButton:
                self.addRequested.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self._add_at(event.position().toPoint()) is not None:
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.count() and self.sound:
            p = QPainter(self.viewport())
            p.setPen(QColor('#b8b5d0'))
            p.drawText(self.viewport().rect().adjusted(10, 4, -10, -4),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                       tr('No sounds match. Try another keyword or category.'))
            p.end()
