"""One row of optional timeline commands with whole-button paging."""
from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtWidgets import QSizePolicy, QWidget

from .i18n import tr
from .i18n_widgets import QToolButton


class TimelineTools(QWidget):
    """Only the active page occupies the viewport. Keep Qt's native Tab chain.

    Laying the other pages outside the clip rectangle, like a scroll area,
    retains focus traversal and shortcuts without making any button narrower.
    The arrow buttons and the keyboard always move by whole controls.
    """

    _gap = 5
    _arrow = 24

    def __init__(self, buttons):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.buttons = buttons
        self._page = 0
        self.previous = self._arrow_button(-1, tr('Show previous timeline tools'))
        for button in buttons:
            button.setParent(self)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            button.installEventFilter(self)
        self.next = self._arrow_button(1, tr('Show next timeline tools'))
        self.setStyleSheet("""
            TimelineTools { background: transparent; }
            QToolButton { border: 1px solid #2d3346; border-radius: 5px; background: #161922; }
            QToolButton:hover { background: #252a38; }
            QToolButton:disabled { color: #606577; border-color: transparent; }
            QToolButton:focus, QPushButton#timelineChip:focus { border-color: #9981ff; }
        """)

    def _arrow_button(self, direction, label):
        button = QToolButton(self)
        button.setArrowType(Qt.ArrowType.LeftArrow if direction < 0 else Qt.ArrowType.RightArrow)
        button.setToolTip(label)
        button.setAccessibleName(label)
        button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        button.clicked.connect(lambda: self._arrange(self._page + direction))
        return button

    def _sizes(self):
        return [b.sizeHint().expandedTo(b.minimumSizeHint()).expandedTo(b.minimumSize())
                for b in self.buttons]

    def _row_width(self, sizes):
        return sum(s.width() for s in sizes) + self._gap * (len(sizes) - 1)

    def sizeHint(self):
        sizes = self._sizes()
        return QSize(self._row_width(sizes), max(s.height() for s in sizes))

    def minimumSizeHint(self):
        sizes = self._sizes()
        return QSize(max(s.width() for s in sizes) + 2 * (self._arrow + self._gap),
                     max(s.height() for s in sizes))

    def _arrange(self, page=None):
        sizes = self._sizes()
        step = self._arrow + self._gap
        paging = self._row_width(sizes) > self.width()
        margin = step if paging else 0
        pages = [[]]
        x = margin
        for button, size in zip(self.buttons, sizes):
            if pages[-1] and x + size.width() > self.width() - margin:
                pages.append([])
                x = margin
            pages[-1].append((button, x, size))
            x += size.width() + self._gap
        # Font, language or selection changes can all alter the page boundaries.
        if page is None:
            page = next((i for i, row in enumerate(pages) if any(b.hasFocus() for b, _, _ in row)),
                        self._page)
        self._page = max(0, min(page, len(pages) - 1))
        h = self.height()
        for i, row in enumerate(pages):
            for button, x, size in row:
                button.setGeometry(x + (i - self._page) * self.width(),
                                   (h - size.height()) // 2, size.width(), size.height())
        # Keep keyboard focus in the tools when a page arrow reaches its
        # limit, before Qt can send it to a different editor panel.
        if ((self.previous.hasFocus() and self._page == 0)
                or (self.next.hasFocus() and self._page == len(pages) - 1)):
            focus = next((b for b, _, _ in pages[self._page] if b.isEnabled()), None)
            if focus is not None:
                focus.setFocus(Qt.FocusReason.OtherFocusReason)
        for arrow, x, enabled in ((self.previous, 0, self._page > 0),
                                  (self.next, self.width() - self._arrow, self._page < len(pages) - 1)):
            arrow.setGeometry(x, 0, self._arrow, h)
            arrow.setVisible(paging)
            arrow.setEnabled(enabled)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.FocusIn:
            self._arrange()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange()

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.Type.LayoutRequest:
            self.updateGeometry()
            self._arrange()
        return result
