"""One native window for independently editable project sessions."""
from PySide6.QtCore import QTimer, Qt
from PySide6.QtWidgets import QTabBar, QTabWidget, QVBoxLayout, QWidget

from .i18n import locale_events, tr


class ProjectTabs(QWidget):
    def __init__(self, original):
        super().__init__()
        self.setObjectName('cutCatProjectWindow')
        self.setMinimumSize(original.minimumSize())
        self.resize(original.size())
        self.move(original.pos())
        self.setWindowIcon(original.windowIcon())
        self.original = original
        self._active = None
        self._closing_group = False
        self._confirming_close = False
        self._draft_counter = 0
        self.tabs = QTabWidget(self)
        self.tabs.setObjectName('cutCatProjectTabs')
        self.tabs.setDocumentMode(True)
        self.tabs.setTabsClosable(True)
        self.tabs.setElideMode(Qt.TextElideMode.ElideRight)
        self.tabs.tabBar().setAutoHide(True)
        self.tabs.tabBar().setExpanding(False)
        self.setStyleSheet("""
            QWidget#cutCatProjectWindow { background: #0e0e14; }
            QTabWidget#cutCatProjectTabs::pane { border: 0; background: #121218; }
            QTabWidget#cutCatProjectTabs QTabBar { background: #0e0e14; border-bottom: 1px solid #262538; }
            QTabWidget#cutCatProjectTabs QTabBar::tab {
                color: #a6a3bd; background: #161622; padding: 7px 16px; margin-right: 3px;
                border-top-left-radius: 7px; border-top-right-radius: 7px;
                border: 1px solid #222134; border-bottom: 0;
                border-top: 2px solid transparent;
            }
            QTabWidget#cutCatProjectTabs QTabBar::tab:hover { color: #eeeaff; background: #201f33; border-color: #363354; }
            QTabWidget#cutCatProjectTabs QTabBar::tab:selected {
                color: #ffffff; background: #26223d; border: 1px solid #4c3e82; border-bottom: 0;
                border-top: 2px solid #9a7bff; font-weight: 600;
            }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        layout.addWidget(self.tabs)
        self.tabs.currentChanged.connect(self._activate)
        self.tabs.tabCloseRequested.connect(self._close_tab)
        locale_events.changed.connect(self._relabel)
        self._add(original,0)
        for side in (QTabBar.ButtonPosition.LeftSide,QTabBar.ButtonPosition.RightSide):
            button = self.tabs.tabBar().tabButton(0,side)
            if button is not None:
                self.tabs.tabBar().setTabButton(0,side,None)
                button.deleteLater()

    def _add(self,page,number):
        page._project_tabs = self
        page._project_tab_number = number
        page.menuBar().setNativeMenuBar(False)
        page.setParent(self.tabs,Qt.WindowType.Widget)
        index = self.tabs.addTab(page,'')
        page.windowTitleChanged.connect(lambda title:self._page_title(page,title))
        self._page_title(page,page.windowTitle())
        return index

    def _page_title(self,page,title):
        index = self.tabs.indexOf(page)
        if index < 0:
            return
        custom_label = getattr(page, '_custom_tab_title', '')
        number = page._project_tab_number
        if custom_label:
            label = custom_label
        else:
            label = tr('Original project') if not number else tr('AI draft') + (f' {number}' if number>1 else '')
        self.tabs.setTabText(index,label+(' *' if page.dirty else ''))
        self.tabs.setTabToolTip(index,title)
        if page is self.tabs.currentWidget():
            self.setWindowTitle(title)

    def _relabel(self,*_):
        for page in self.pages():
            self._page_title(page,page.windowTitle())

    def pages(self):
        return tuple(self.tabs.widget(i) for i in range(self.tabs.count()))

    def add_draft(self,page):
        self._draft_counter += 1
        index = self._add(page,self._draft_counter)
        self.tabs.setCurrentIndex(index)

    def _activate(self,_index):
        page = self.tabs.currentWidget()
        previous,self._active = self._active,page
        if previous is not None and previous is not page and not previous.closing:
            previous._suspend_project_tab()
        if page is not None:
            self._page_title(page,page.windowTitle())
            if previous is not page and not page.closing and not self._closing_group:
                page._resume_project_tab()

    def _close_tab(self,index):
        page = self.tabs.widget(index)
        if page is not None and page is not self.original and not self._closing_group and not self._confirming_close:
            # A saved, idle draft needs no confirmation. Closing it from
            # the tab bar must not suspend playback in the current project.
            if page.dirty or page.jobs:
                self.tabs.setCurrentWidget(page)
            page.close()

    def page_closed(self,page):
        index = self.tabs.indexOf(page)
        if index >= 0:
            if page is self._active:
                self._active = None
            self.tabs.removeTab(index)
        if not self.tabs.count():
            QTimer.singleShot(0,self,self.close)

    def closeEvent(self,event):
        if not self.tabs.count():
            event.accept()
            return
        event.ignore()
        if self._closing_group or self._confirming_close:
            return
        pages = self.pages()
        if len(pages)==1:
            pages[0].close()
            return
        if any(page.jobs or page.closing or page._restoring for page in pages):
            self.tabs.currentWidget().statusBar().showMessage(
                tr('Finish or cancel running jobs before closing this window.'),7000)
            return
        # Two passes: cancel must not discard any other tab's unsaved changes.
        self._confirming_close = True
        return_to = self.tabs.currentWidget()
        try:
            # Tab changes here are intentional. Compare document states, not
            # playback epochs. A later dialog may change an earlier document.
            reviewed = {p: p._document_state() for p in pages}
            for page in (return_to,*(p for p in pages if p is not return_to)):
                self.tabs.setCurrentWidget(page)
                if not page.confirm_discard():
                    if return_to in self.pages():
                        self.tabs.setCurrentWidget(return_to)
                    return
                reviewed[page] = page._document_state()  # includes a successful Save
                if self.pages() != pages or self.tabs.currentWidget() is not page:
                    if return_to in self.pages():
                        self.tabs.setCurrentWidget(return_to)
                    return
            if any(p.jobs or p.closing or p._document_state() != reviewed[p] for p in pages):
                self.tabs.setCurrentWidget(return_to)
                return_to.statusBar().showMessage(
                    tr('The project or active tab changed. Review your edits and try again.'), 8000)
                return
            self._closing_group = True
            for page in reversed(pages):
                page._project_tabs_close_confirmed = True
                page.close()
        finally:
            self._confirming_close = False


def project_tab_host(page):
    host = getattr(page,'_project_tabs',None)
    if host is not None:
        return host
    visible = page.isVisible()
    state = page.windowState()
    host = ProjectTabs(page)
    if visible:
        host.setWindowState(state)
        host.show()
    return host
