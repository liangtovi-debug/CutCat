"""Shared, native-font-aware typography and form layout for the Qt editor.

The stylesheet supplies colours and states.  Geometry is based on the actual
font metrics, rather than a fixed pixel font or a fixed text height.  Forms keep
one label column while there is room, and become consistently stacked on narrow
panels.  No editor values, signals, or workspace visibility are changed here.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QRect, QTimer, Qt
from PySide6.QtGui import QFont, QFontDatabase, QFontMetrics
from shiboken6 import isValid
from PySide6.QtWidgets import (
    QAbstractSpinBox, QComboBox, QFormLayout, QLabel, QLineEdit,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider, QStatusBar, QWidget,
)

from .i18n import TranslatedText


STYLE = '''
/* ═══════════════════════════════════════════════════════════════════════════
   CutCat Studio 2.0 — Neutral Obsidian Cinema Design System
   Surface stack: #090A0E canvas -> #111319 panels -> #161922 elevated controls
   Hairlines: #1E222E / #252A38   |   Disciplined Accent: #7C5CFF
   ═══════════════════════════════════════════════════════════════════════════ */
QMainWindow, QWidget { background: #090A0E; color: #ECEEF5; }
QLabel { background: transparent; font-weight: 400; color: #E4E7F2; }
QLabel[formLabel="true"] { color: #969DB5; font-weight: 400; }
QLabel[sectionHeading="true"] { color: #9BA2BA; font-weight: 600; letter-spacing: 0.5px; }
QLabel[secondaryText="true"] { color: #7C8299; }

QFrame#headerBar {
    background: #0D0F15;
    border: 1px solid #1E222E;
    border-radius: 10px;
}
QFrame#panelCard {
    background: #111319;
    border: 1px solid #1E222E;
    border-radius: 10px;
}
QFrame#timelineBar {
    background: #111319;
    border: 1px solid #1E222E;
    border-radius: 10px;
}
QFrame#studioIconRail {
    background: #0C0E14;
    border: 0px;
    border-right: 1px solid #1D212D;
    border-top-left-radius: 9px;
    border-bottom-left-radius: 9px;
}
QToolButton#studioRailBtn {
    background: transparent;
    border: 0px;
    border-left: 3px solid transparent;
    border-radius: 0px;
    color: #7D849B;
    font-size: 7.5pt;
    font-weight: 500;
    padding: 5px 2px 4px 0px;
}
QToolButton#studioRailBtn:hover:!checked {
    background: #141722;
    color: #E4E7F2;
}
QToolButton#studioRailBtn:checked {
    background: #161529;
    border-left: 3px solid #7C5CFF;
    color: #FFFFFF;
    font-weight: 600;
}
QWidget#audioLevelMeter {
    background: #0B0D12;
    border: 1px solid #1E222E;
    border-radius: 8px;
}
QFrame#workspaceSwitch {
    background: #151822;
    border: 1px solid #232836;
    border-radius: 8px;
}
QFrame#projectSpecPill {
    background: #141720;
    border: 1px solid #232836;
    border-radius: 8px;
}
QFrame#projectSpecPill QComboBox {
    background: transparent;
    border: 0px;
    border-radius: 6px;
    padding: 0px 16px 0px 8px;
    min-height: 22px;
    max-height: 22px;
    color: #D8DDF0;
    font-size: 8.5pt;
    font-weight: 500;
}
QFrame#projectSpecPill QComboBox:hover {
    background: #1D2130;
    color: #FFFFFF;
}
QFrame#projectSpecPill QComboBox#layoutModeChoice {
    background: #201C3A;
    border: 1px solid #3C3270;
    color: #ECE7FF;
    font-weight: 600;
}
QFrame#projectSpecPill QComboBox#layoutModeChoice:hover {
    background: #2B244E;
    border-color: #7C5CFF;
    color: #FFFFFF;
}
QPushButton#studioDrawerHeader {
    background: #13161F;
    border: 1px solid #1F2433;
    border-radius: 7px;
    padding: 3px 9px;
    text-align: left;
    color: #8E95AE;
    font-size: 8.5pt;
    font-weight: 500;
}
QPushButton#studioDrawerHeader:hover {
    background: #1A1E2B;
    border-color: #30374D;
    color: #ECEEF5;
}
QPushButton#studioDrawerHeader:checked {
    background: #181A28;
    border-color: #363C56;
    color: #E2E5F0;
}
QFrame#studioDrawerBody {
    background: transparent;
    border: 0px;
}

QMenuBar {
    background: #0D0F15;
    color: #9BA1B7;
    border-bottom: 1px solid #1C202B;
    padding: 5px 8px;
    spacing: 2px;
    font-weight: 500;
}
QMenuBar::item {
    background: transparent;
    padding: 5px 9px;
    margin: 2px 0px;
    border-radius: 6px;
    border: 1px solid transparent;
    font-size: 9pt;
}
QWidget#topBarLeft, QWidget#topBarRight {
    background: transparent;
    min-height: 28px;
    max-height: 32px;
}
QWidget#topBarRight QPushButton {
    padding: 0px 9px;
    min-height: 24px;
    max-height: 24px;
    font-size: 8.5pt;
    border-radius: 7px;
}
QWidget#topBarRight QPushButton#primary {
    padding: 0px 12px;
    min-height: 24px;
    max-height: 24px;
    font-size: 8.5pt;
    border-radius: 7px;
}
QWidget#topBarRight QPushButton#workspaceMode {
    padding: 0px 9px;
    min-height: 22px;
    max-height: 22px;
    font-size: 8.5pt;
}
QWidget#topBarRight QPushButton#homeProjectButton {
    background: #151822;
    border: 1px solid #242938;
    border-radius: 7px;
    padding: 0px;
    min-width: 28px;
    max-width: 28px;
    min-height: 24px;
    max-height: 24px;
}
QWidget#topBarRight QPushButton#homeProjectButton:hover {
    background: #1E2230;
    border-color: #3E465E;
}
QWidget#topBarRight QPushButton#homeProjectButton:pressed {
    background: #23203D;
    border-color: #7C5CFF;
}
QWidget#topBarRight QComboBox {
    padding: 0px 16px 0px 7px;
    min-height: 24px;
    max-height: 24px;
    font-size: 8.5pt;
}
QMenuBar::item:selected {
    background: #181C27;
    border: 1px solid #272D3E;
    color: #FFFFFF;
}
QMenuBar::item:pressed {
    background: #221E3A;
    border: 1px solid #7C5CFF;
    color: #FFFFFF;
}
QMenu {
    background: #141720;
    border: 1px solid #262B3A;
    border-radius: 10px;
    padding: 6px;
    opacity: 248;
}
QMenu::item {
    padding: 7px 32px 7px 12px;
    border-radius: 6px;
    color: #E4E7F2;
    margin: 1px 0px;
}
QMenu::item:selected {
    background: #7C5CFF;
    color: #FFFFFF;
}
QMenu::item:disabled {
    color: #5C6278;
    background: transparent;
}
QMenu::icon {
    padding-left: 6px;
}
QMenu::separator {
    height: 1px;
    background: #222634;
    margin: 5px 8px;
}
QMenu::indicator {
    width: 14px;
    height: 14px;
    margin-left: 6px;
}

QToolBar { background: #111319; border: 0; spacing: 6px; padding: 6px; }

QPushButton {
    background: #181B24;
    border: 1px solid #252A38;
    border-radius: 7px;
    padding: 5px 9px;
    color: #E2E5F0;
    font-weight: 400;
}
QPushButton:hover { background: #202432; border-color: #3A4158; color: #FFFFFF; }
QPushButton:pressed { background: #141720; }
QPushButton:focus { border-color: #7C5CFF; }
QPushButton:checked { background: #231E3D; border-color: #7C5CFF; color: #FFFFFF; }
QPushButton:disabled { color: #5C6278; background: #13151C; border-color: #1E222E; }

QPushButton#primary {
    background: #7C5CFF;
    border: 1px solid #8E73FF;
    border-radius: 8px;
    color: #FFFFFF;
    font-weight: 600;
    padding: 5px 14px;
}
QPushButton#primary:hover {
    background: #8B6FFF;
    border-color: #A68FFF;
}
QPushButton#primary:pressed { background: #6A4AE8; }
QPushButton#primary:disabled {
    color: #9389BF;
    background: #252040;
    border-color: #393163;
}

QPushButton#headerIcon {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 4px;
}
QPushButton#headerIcon:hover {
    background: #1D212E;
    border-color: #2E3447;
}
QPushButton#headerIcon:pressed { background: #141720; }

QComboBox#uiLanguage, QComboBox#canvasPreset, QComboBox#movieEngine {
    background: #151822;
    border: 1px solid #242938;
    border-radius: 7px;
    padding: 4px 20px 4px 9px;
    color: #E2E5F0;
    font-weight: 500;
}
QComboBox#uiLanguage:hover, QComboBox#canvasPreset:hover, QComboBox#movieEngine:hover {
    background: #1D212E;
    border-color: #3E465E;
}

QLabel#formatBadge {
    background: #141720;
    border: 1px solid #222634;
    border-radius: 7px;
    padding: 4px 10px;
    color: #8F95AC;
    font-size: 8.5pt;
}
QLabel#appleLogBadge {
    background: transparent;
    border: 0px;
    padding: 1px 2px;
    color: #6E748B;
    font-size: 8pt;
}
QLabel#clipIdentityCard {
    background: #151822;
    border: 1px solid #222634;
    border-radius: 7px;
    padding: 4px 9px;
    color: #ECEEF5;
    font-size: 8.5pt;
    font-weight: 500;
}
QLabel#positionReadout {
    background: transparent;
    border: 0px;
    padding: 1px 4px;
    color: #C7CEE2;
    font-family: Consolas, "Cascadia Mono", monospace;
    font-weight: 600;
}

QPushButton#sentenceMovie {
    background: #181629;
    color: #E8E3FF;
    border: 1px solid #4E3E94;
    border-radius: 7px;
    padding: 5px 12px;
    font-weight: 600;
}
QPushButton#sentenceMovie:hover {
    background: #231E3D;
    border-color: #7C5CFF;
    color: #FFFFFF;
}
QPushButton#sentenceMovie:pressed { background: #1B1730; }

QPushButton#quickMovie {
    background: #151822;
    color: #DCE0EE;
    border: 1px solid #252A38;
    border-radius: 7px;
    padding: 5px 11px;
    font-weight: 500;
}
QPushButton#quickMovie:hover {
    background: #1E2230;
    border-color: #3E465E;
    color: #FFFFFF;
}
QPushButton#quickMovie:pressed { background: #141720; }

QPushButton#timelineChip {
    background: #161922;
    border: 1px solid #232836;
    border-radius: 6px;
    padding: 3px 8px;
    color: #C8CEDF;
    font-weight: 500;
}
QPushButton#timelineChip:hover {
    background: #202432;
    border-color: #3E465E;
    color: #FFFFFF;
}
QPushButton#secondaryAccent {
    background: #171628;
    border: 1px solid #453A7A;
    border-radius: 7px;
    padding: 5px 10px;
    color: #DED7FF;
    font-weight: 600;
}
QPushButton#secondaryAccent:hover {
    background: #211E3A;
    border-color: #7C5CFF;
    color: #FFFFFF;
}
QPushButton#secondaryAccent:pressed { background: #161426; }
QPushButton#scopesToggle:checked {
    background: #231E3D;
    border: 1px solid #7C5CFF;
    color: #FFFFFF;
}
QPushButton#liveQualityButton::menu-indicator {
    image: none;
    width: 0px;
}
QPushButton#submitSentenceMovie {
    background: #7C5CFF;
    border: 1px solid #8E73FF;
    border-radius: 7px;
    color: #FFFFFF;
    font-weight: 600;
    padding: 7px 16px;
}
QPushButton#submitSentenceMovie:hover {
    background: #8B6FFF;
    border-color: #A68FFF;
}
QDialog#sentenceMovieDialog {
    background: #111319;
}
QPlainTextEdit#sentenceMovieRequest {
    background: #0D0F15;
    border: 1px solid #262B3A;
    border-radius: 8px;
    padding: 8px 10px;
    color: #ECEEF5;
}
QPlainTextEdit#sentenceMovieRequest:focus {
    border: 1.5px solid #7C5CFF;
}
QLabel#timecodeReadout {
    color: #D2D7E8;
    font-family: Consolas, "Cascadia Mono", monospace;
    font-size: 9.5pt;
    font-weight: 600;
    padding: 2px 9px;
    background: #151822;
    border: 1px solid #222634;
    border-radius: 6px;
}
QWidget#timelineBar QScrollArea {
    background: #0B0D12;
    border: 1px solid #1C202B;
    border-radius: 7px;
}

QPushButton[iconOnly="true"] { padding: 4px; }
QPushButton#mediaImportButton {
    background: #7C5CFF;
    border: 1px solid #8E73FF;
    border-radius: 7px;
    color: #FFFFFF;
    font-weight: 600;
    padding: 4px;
}
QPushButton#mediaImportButton:hover {
    background: #8B6FFF;
    border-color: #A68FFF;
    color: #FFFFFF;
}

QPushButton#playButton {
    background: #7C5CFF;
    border: 1px solid #8E73FF;
    border-radius: 16px;
    color: #FFFFFF;
    font-weight: 600;
    min-width: 32px;
    min-height: 32px;
    padding: 4px;
}
QPushButton#playButton:hover { background: #8B6FFF; border-color: #A68FFF; }
QPushButton#playButton:pressed { background: #6A4AE8; }
QPushButton#playButton:disabled { background: #24203C; border-color: #393161; }

QPushButton#iconAction {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 7px;
    padding: 4px;
}
QPushButton#iconAction:hover { background: #1D212E; border-color: #2D3346; }
QPushButton#iconAction:pressed { background: #151822; }
QPushButton#iconAction:checked {
    background: #231E3D;
    border-color: #7C5CFF;
}
QPushButton#iconAction:disabled { background: transparent; border-color: transparent; }

QPushButton#workspaceMode {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    color: #8B91A6;
    padding: 4px 12px;
    font-weight: 500;
}
QPushButton#workspaceMode:hover:!checked { color: #ECEEF5; background: #1D212E; }
QPushButton#workspaceMode:checked {
    background: #7C5CFF;
    border: 1px solid #8E73FF;
    color: #FFFFFF;
    font-weight: 600;
}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {
    background: #161922;
    border: 1px solid #242938;
    border-radius: 7px;
    padding: 5px 8px;
    color: #ECEEF5;
    selection-background-color: #7C5CFF;
    selection-color: #FFFFFF;
    font-weight: 400;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus, QTextEdit:focus { border-color: #7C5CFF; background: #191D28; }
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {
    color: #5C6278; background: #12141B; border-color: #1D212C;
}
QComboBox { padding-right: 22px; }
QComboBox::drop-down { width: 20px; border: 0; }
QComboBox::down-arrow { image: url("__DOWN_ARROW__"); width: 10px; height: 6px; }
QSpinBox, QDoubleSpinBox { padding-right: 22px; }
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border; subcontrol-position: top right; width: 20px;
    border-left: 1px solid #222634; border-bottom: 1px solid #222634;
    border-top-right-radius: 6px;
    background: transparent;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; subcontrol-position: bottom right; width: 20px;
    border-left: 1px solid #222634;
    border-bottom-right-radius: 6px;
    background: transparent;
}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: #232736; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url("__UP_ARROW__"); width: 8px; height: 5px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url("__DOWN_ARROW__"); width: 8px; height: 5px; }
QComboBox QAbstractItemView {
    background: #141720;
    border: 1px solid #282E3F;
    selection-background-color: #7C5CFF;
    selection-color: #FFFFFF;
    padding: 4px;
}

QListWidget, QTableWidget, QTreeWidget {
    background: #0D0F15;
    border: 1px solid #1E222E;
    border-radius: 8px;
    color: #E4E7F2;
    outline: 0;
}
QListWidget::item, QTreeWidget::item {
    padding: 5px 8px;
    border-radius: 6px;
    margin: 2px;
}
QListWidget::item:hover, QTreeWidget::item:hover { background: #181C27; }
QListWidget::item:selected, QTreeWidget::item:selected {
    background: #211D3B;
    color: #FFFFFF;
    border: 1px solid #7C5CFF;
}
QTreeWidget#mediaBinTree::item { padding: 2px 7px; margin: 0px 1px; }
QTreeWidget::branch { background: #0D0F15; }
QTreeWidget::branch:selected { background: #0D0F15; }
QListWidget::item:focus { border: 1px solid #7C5CFF; }
QListWidget[assetGrid="true"] {
    background: transparent;
    border: 0;
    padding: 0;
}
QListWidget[assetGrid="true"]::item { margin: 0; padding: 0; border: 0; }
QPushButton#soundCatChip {
    background: #151822;
    border: 1px solid #232836;
    border-radius: 7px;
    padding: 3px 6px;
    font-size: 8.5pt;
    color: #9DA4BC;
}
QPushButton#soundCatChip:hover {
    background: #1E2230;
    border-color: #3A4158;
    color: #ECEEF5;
}
QPushButton#soundCatChip:checked {
    background: #7C5CFF;
    border-color: #8E73FF;
    color: #FFFFFF;
    font-weight: 600;
}
QHeaderView::section {
    background: #151822; color: #9DA4BC; padding: 6px 8px;
    border: 0; border-bottom: 1px solid #232836;
}

QScrollArea { border: 0; background: transparent; }
QScrollBar:vertical { background: transparent; width: 7px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 7px; margin: 0; }
QScrollBar::handle:vertical { background: #292E3F; min-height: 28px; border: 1px solid transparent; border-radius: 3px; }
QScrollBar::handle:horizontal { background: #292E3F; min-width: 28px; border: 1px solid transparent; border-radius: 3px; }
QScrollBar::handle:hover { background: #434B66; }
QScrollBar::handle:pressed { background: #7C5CFF; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; background: transparent; border: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }

/* Flat modern section dividers — no dated nested QGroupBox frames */
QGroupBox {
    background: transparent;
    border: 0px;
    border-top: 1px solid #1E222E;
    border-radius: 0px;
    margin-top: 14px;
    padding: 10px 2px 4px 2px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 0px;
    padding: 0 8px 0 0;
    background: #111319;
    color: #969DB5;
    letter-spacing: 0.4px;
}

QTabWidget::pane {
    background: #111319;
    border: 1px solid #1E222E;
    border-radius: 10px;
    top: -1px;
}
QTabBar::tab {
    background: #161922;
    color: #8E94AA;
    padding: 3px 10px;
    margin-right: 3px;
    margin-bottom: 2px;
    border-radius: 7px;
    border: 1px solid #222634;
    font-weight: 500;
}
QTabBar::tab:selected, QTabBar::tab:selected:disabled {
    background: #7C5CFF;
    color: #FFFFFF;
    border-color: #8E73FF;
    font-weight: 600;
}
QTabBar::tab:hover:!selected { background: #1E2230; border-color: #363D52; color: #ECEEF5; }
QTabBar::tab:disabled { color: #565C72; }

/* Studio 2.0 borderless underline top inspector tabs (direct child only) */
QTabWidget#sideTabs::pane {
    background: #111319;
    border: 1px solid #1E222E;
    border-radius: 10px;
    top: 0px;
}
QTabWidget#sideTabs > QTabBar::tab {
    background: transparent;
    border: 0px;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    color: #868CA3;
    padding: 6px 7px 6px 7px;
    margin-right: 2px;
    margin-bottom: 0px;
    font-size: 9pt;
    font-weight: 500;
}
QTabWidget#sideTabs > QTabBar::tab:hover:!selected {
    background: transparent;
    color: #ECEEF5;
    border-bottom: 2px solid #2E3447;
}
QTabWidget#sideTabs > QTabBar::tab:selected, QTabWidget#sideTabs > QTabBar::tab:selected:disabled {
    background: transparent;
    color: #FFFFFF;
    border-bottom: 2px solid #7C5CFF;
    font-weight: 600;
}
QTabWidget#inspectorSubTabs::pane {
    background: transparent;
    border: 0px;
    top: 2px;
}
QTabWidget#inspectorSubTabs > QTabBar::tab {
    padding: 3px 11px;
    border-radius: 7px;
}
QWidget#scopesCard {
    background: #090B10;
    border: 1px solid #1E222E;
    border-radius: 9px;
}
QStatusBar {
    background: #090A0E;
    border-top: 1px solid #191D28;
    color: #747A91;
    font-size: 8.5pt;
}
QStatusBar::item { border: 0; }
QPushButton#updateNotice {
    background: #1F1B36;
    border: 1px solid #6E54D6;
    border-radius: 6px;
    color: #E7E0FF;
    padding: 2px 8px;
    font-weight: 600;
}
QPushButton#updateNotice:hover { background: #2D2650; border-color: #7C5CFF; }

QCheckBox { background: transparent; spacing: 7px; font-weight: 400; color: #E2E5F0; }
QCheckBox::indicator {
    width: 15px; height: 15px;
    border-radius: 4px;
    border: 1px solid #353C52;
    background: #151822;
}
QCheckBox::indicator:hover { border-color: #7C5CFF; }
QCheckBox::indicator:checked {
    background: #7C5CFF;
    border-color: #9378FF;
}
QCheckBox:focus { color: #FFFFFF; }
QCheckBox:disabled { color: #5C6278; }

QProgressBar {
    border: 1px solid #232836;
    border-radius: 5px;
    text-align: center;
    background: #141720;
    color: #9DA4BC;
    font-size: 8pt;
    max-height: 8px;
}
QProgressBar::chunk {
    background: #7C5CFF;
    border-radius: 4px;
}

QSlider::groove:horizontal {
    background: #222634;
    height: 3px;
    border-radius: 1px;
}
QSlider::sub-page:horizontal {
    background: #7C5CFF;
    height: 3px;
    border-radius: 1px;
}
QSlider::handle:horizontal {
    background: #ECEEF5;
    border: 2px solid #7C5CFF;
    width: 11px;
    height: 11px;
    margin: -5px 0;
    border-radius: 6px;
}
QSlider::handle:horizontal:hover, QSlider::handle:horizontal:focus {
    background: #FFFFFF;
    border-color: #A086FF;
}

QSplitter::handle { background: #090A0E; }
QSplitter::handle:horizontal { width: 5px; }
QSplitter::handle:vertical { height: 5px; }
QSplitter::handle:hover { background: #2C274A; border-radius: 2px; }

QDialog {
    background: #111319;
    color: #ECEEF5;
}
QToolTip {
    color: #ECEEF5;
    background: #161922;
    border: 1px solid #30374B;
    border-radius: 7px;
    padding: 5px 8px;
}
'''

_ICON_DIRECTORY = Path(__file__).resolve().parent / 'assets' / 'ui'
STYLE = STYLE.replace('__DOWN_ARROW__', (_ICON_DIRECTORY / 'chevron-down.svg').as_posix())
STYLE = STYLE.replace('__UP_ARROW__', (_ICON_DIRECTORY / 'chevron-up.svg').as_posix())

_GENERIC_UI_FAMILIES = {'sans serif', 'sans-serif', 'system', 'default'}


def _resolve_native_ui_font(font: QFont) -> QFont:
    """Resolve Windows' generic offscreen alias to an installed UI family.

    The Windows offscreen platform can report "Sans Serif" instead of its
    installed UI face.  Its fallback metrics can differ substantially from the
    actual desktop font.  Keep explicit user families and secondary CJK fallback
    families; use no downloaded, bundled, or test-only font.
    """
    resolved = QFont(font)
    if sys.platform != 'win32' or resolved.family().casefold() not in _GENERIC_UI_FAMILIES:
        return resolved
    installed = {family.casefold(): family for family in QFontDatabase.families()}
    for candidate in ('Segoe UI', 'Arial'):
        if candidate.casefold() in installed:
            resolved.setFamilies([installed[candidate.casefold()], *resolved.families()[1:]])
            break
    return resolved


@dataclass(frozen=True)
class LayoutTokens:
    """Logical pixels derived from the resolved native UI font."""

    spacing: int
    label_width: int
    control_height: int
    column_breakpoint: int

    @classmethod
    def from_font(cls, font: QFont) -> 'LayoutTokens':
        metrics = QFontMetrics(font)
        line = metrics.lineSpacing()
        spacing = max(6, math.ceil(line / 2))
        return cls(
            spacing=spacing,
            label_width=math.ceil(line * 7.5),
            control_height=line + 2 * spacing,
            column_breakpoint=math.ceil(line * 22),
        )


class _FormLayoutController(QObject):
    """Reflow labels after layout/resize/font changes, without touching values."""

    def __init__(self, root: QWidget):
        super().__init__(root)
        self.root = root
        self.forms: list[QFormLayout] = []
        self._watched: set[QWidget] = set()
        self._pending = False
        self._refreshing = False
        self._queued_refresh = False
        self._playing_video = False
        self._transport_layout_pending = False
        root.installEventFilter(self)
        self.refresh()

    def set_transport_running(self, running):
        """Fold timecode-only root requests into the next idle layout pass."""
        self._playing_video = running
        if not running and self._transport_layout_pending:
            self._transport_layout_pending = False
            self.schedule()

    def eventFilter(self, watched, event):
        # A changing timecode posts a root layout request on each playback
        # update. Qt still runs its own layout. Defer only our full scan of
        # all form labels, never a resize, new control, font or locale change.
        if (self._playing_video and watched is self.root
                and event.type() == QEvent.Type.LayoutRequest):
            self._transport_layout_pending = True
            return False
        # Include controls created directly from Qt, outside i18n_widgets.
        # Ignore to propagate to a surrounding scroll area. Preserve the
        # actual scrollbar, combo popup, viewer and timeline wheel handlers.
        if event.type() == QEvent.Type.Wheel and isinstance(watched, (QAbstractSpinBox, QComboBox, QSlider)):
            event.ignore()
            return True
        if event.type() == QEvent.Type.ToolTip and isinstance(watched, QComboBox):
            self._refresh_combo_tip(watched)
        if event.type() in (
            QEvent.Type.Resize, QEvent.Type.LayoutRequest, QEvent.Type.Show,
            QEvent.Type.FontChange, QEvent.Type.ApplicationFontChange,
        ):
            self.schedule()
        return False

    def schedule(self):
        if not self._pending and not self._refreshing:
            self._pending = True
            QTimer.singleShot(0, self, self._refresh_scheduled)

    def refresh(self):
        # Construction and explicit callers retain the full eager pass, even
        # before a window is shown or while no child window is visible.
        # Consume the dispatch hint before work: reentrant explicit refreshes
        # must not inherit the scheduled pass's visibility scope.
        queued = self._queued_refresh
        self._queued_refresh = False
        self._refresh(queued=queued)

    def _refresh_scheduled(self):
        # Decide from visibility at execution, never from enqueue-time state.
        # Keep the QObject context and zero-argument bound callback unchanged.
        # Public refresh remains the dispatch point for observers/overrides.
        previous = self._queued_refresh
        self._queued_refresh = True
        try:
            self.refresh()
        finally:
            self._queued_refresh = previous

    @staticmethod
    def _inside_scopes(widget, scopes):
        if scopes is None:
            return True
        # QWidget.isAncestorOf stops at child-window boundaries. Ownership
        # still includes nested dialogs/popups, even while those are hidden.
        while widget is not None:
            if widget in scopes:
                return True
            widget = widget.parentWidget()
        return False

    def _scheduled_scopes(self):
        # Dialogs may store their owner in a Python attribute named window.
        if not self.root.isWindow() or QWidget.window(self.root).isVisible():
            # Non-window roots retain full work: showing their containing
            # window need not send Show to a still-hidden controlled tab.
            # Hidden tabs still constrain a visible window's minimum geometry.
            return None
        windows = [widget for widget in self.root.findChildren(QWidget)
                   if widget.isWindow() and widget.isVisible()]
        # No visible child retains the previous full hidden-window behaviour.
        # Otherwise include each selected window's whole subtree, not merely
        # widgets whose own visibility happens to be true. This includes hidden
        # nested child windows owned by a selected visible window.
        if not windows:
            return None
        return [window for window in windows
                if not self._inside_scopes(window.parentWidget(), windows)]

    def _refresh(self, *, queued=False):
        self._pending = False
        self._refreshing = True
        try:
            tokens = LayoutTokens.from_font(self.root.font())
            ownership = {}
            for scroll in self.root.findChildren(QScrollArea):
                if not self._owns(scroll, ownership):
                    continue
                viewport = scroll.viewport()
                if viewport not in self._watched:
                    viewport.installEventFilter(self)
                    self._watched.add(viewport)
            self.forms = [form for form in self.root.findChildren(QFormLayout)
                          if form.parentWidget() is not None and self._owns(form.parentWidget(), ownership)]
            scopes = self._scheduled_scopes() if queued else None
            forms = (self.forms if scopes is None else
                     [form for form in self.forms if form.parentWidget() is not None
                      and self._inside_scopes(form.parentWidget(), scopes)])
            selected_forms = set(forms)
            # Reflow descendants before forms containing their sections.
            for form in reversed(self.forms):
                host = form.parentWidget()
                if host is None:
                    continue
                if host not in self._watched:
                    host.installEventFilter(self)
                    self._watched.add(host)
                if form in selected_forms:
                    self._format_form(form, tokens)
                    ownership.clear()
            # Formatting can synchronously create a child governor or reparent
            # controls. Never carry read-only ancestry results across Qt writes.
            ownership.clear()
            # Preserve post-form discovery of controls that Qt creates lazily
            # during formatting; complete form/viewport watching is above.
            for control in self.root.findChildren(QWidget):
                if not self._owns(control, ownership):
                    continue
                if isinstance(control, (QAbstractSpinBox, QComboBox, QSlider)) and control not in self._watched:
                    control.installEventFilter(self)
                    self._watched.add(control)
                if not self._inside_scopes(control, scopes):
                    continue
                # Fixed-height timeline headers contain compact, keyboard-
                # accessible controls; body-form minimums overflow those rows.
                if isinstance(control, QPushButton) and control.property('compactTimelineControl'):
                    continue
                if control.property('compactTopBar'):
                    continue
                # Stylesheet font-weight rules can otherwise retain the 9pt
                # application font despite a new font on the window.  Resolve
                # the body point size explicitly while retaining each widget's
                # family/weight and intentional heading/note sizes. STYLE
                # owns the size of these compact chrome widgets even though
                # their own styleSheet() is empty. Reapplying the body font
                # there is undone by Qt and posts another LayoutRequest.
                compact_chrome_font = (isinstance(control, (QStatusBar, QProgressBar))
                    or (isinstance(control, QLabel) and control.objectName() in ('timecodeReadout', 'formatBadge', 'appleLogBadge', 'clipIdentityCard'))
                    or (isinstance(control, QPushButton) and control.objectName() in ('soundCatChip', 'studioDrawerHeader', 'smartAudioCard'))
                    or control.objectName() == 'studioRailBtn')
                if not compact_chrome_font and 'font-size' not in control.styleSheet():
                    font = QFont(control.font())
                    changed = False
                    if (font.family().casefold() in _GENERIC_UI_FAMILIES
                            and self.root.font().family().casefold() not in _GENERIC_UI_FAMILIES):
                        font.setFamilies(self.root.font().families())
                        changed = True
                    if font.pointSizeF() != self.root.font().pointSizeF():
                        font.setPointSizeF(self.root.font().pointSizeF())
                        changed = True
                    if changed:
                        control.setFont(font)
                        ownership.clear()
                if isinstance(control, (QLineEdit, QAbstractSpinBox, QComboBox, QPushButton)):
                    # Spinbox editors inherit their parent's height and must not
                    # add a second minimum-height constraint inside its frame.
                    if isinstance(control, QLineEdit) and isinstance(control.parentWidget(), QAbstractSpinBox):
                        continue
                    control_tokens = LayoutTokens.from_font(control.font())
                    if not hasattr(control, '_lumen_original_min_height'):
                        control._lumen_original_min_height = control.minimumHeight()
                    minimum = max(control._lumen_original_min_height, control_tokens.control_height)
                    if control.minimumHeight() != minimum:
                        control.setMinimumHeight(minimum)
                        ownership.clear()
                if isinstance(control, QComboBox):
                    self._format_combo(control)
                    ownership.clear()
                if (isinstance(control, QLabel) and not control.wordWrap()
                        and len(control.text()) > 24 and self._enclosing_scroll(control)):
                    # Explanatory text must not establish the entire inspector's
                    # minimum width (native font advances vary considerably).
                    control.setWordWrap(True)
                    ownership.clear()
            self._fit_label_heights(tokens, forms)
            self._propagate_form_minimums(forms)
        finally:
            self._refreshing = False

    def _owns(self, widget, cache=None):
        # Memoize ancestry only within one refresh. Shared parent chains should
        # be walked once, while later reparenting/new child governors must be
        # observed on the next pass. Callers also clear after synchronous Qt
        # mutations, which can change ancestry/ownership inside this pass.
        cache = {} if cache is None else cache
        trail = []
        while widget is not None:
            if widget in cache:
                owned = cache[widget]
                break
            if widget is self.root:
                owned = True
                break
            trail.append(widget)
            if getattr(widget, '_lumen_layout_controller', None) is not None:
                owned = False
                break
            widget = widget.parentWidget()
        else:
            owned = False
        for ancestor in trail:
            cache[ancestor] = owned
        return owned

    def _propagate_form_minimums(self, forms=None):
        """Invalidate stale hidden-tab QWidgetItem caches only after a change.

        A nested QBoxLayout can retain a section's old two-column minimum even
        after its form has stacked. Hidden tab pages still constrain every tab.
        Propagate the actual minima bottom-up; the stored signature prevents
        LayoutRequest events from producing a perpetual refresh loop.
        """
        affected_scrolls = set()
        for form in reversed(self.forms if forms is None else forms):
            host = form.parentWidget()
            if host is None:
                continue
            minimum = (host.minimumSizeHint().toTuple(), form.minimumSize().toTuple())
            if getattr(form, '_lumen_minimum_signature', None) == minimum:
                continue
            form._lumen_minimum_signature = minimum
            widget = host
            while widget is not None:
                layout = widget.layout()
                if layout is not None:
                    layout.invalidate()
                widget.updateGeometry()
                if isinstance(widget, QScrollArea) and self._owns(widget):
                    affected_scrolls.add(widget)
                widget = widget.parentWidget()

        def depth(widget):
            result = 0
            while widget is not None:
                result += 1
                widget = widget.parentWidget()
            return result

        # A scroll area otherwise keeps its old two-column body width until
        # the *next* event-loop turn, even though the form has already stacked.
        # Publish just these layout changes, inner scrolls before outer ones.
        # Do not pump the event queue: worker or playback callbacks must not
        # reenter layout, and unrelated windows/independent governors stay alone.
        for scroll in sorted((scroll for scroll in affected_scrolls if isValid(scroll)),
                             key=depth, reverse=True):
            if isValid(scroll) and self._owns(scroll):
                QCoreApplication.sendEvent(scroll, QEvent(QEvent.Type.LayoutRequest))

    def _fit_label_heights(self, tokens: LayoutTokens, forms=None):
        # QFormLayout can calculate a stacked label's height for the entire
        # row, then allocate only its smaller sizeHint width. Mixed CJK/Latin
        # fallback fonts also sometimes need one extra pixel beyond lineSpacing.
        # Measure the actual allocated text width to avoid clipping either case.
        for form in (self.forms if forms is None else forms):
            stacked = form.rowWrapPolicy() == QFormLayout.RowWrapPolicy.WrapAllRows
            for row in range(form.rowCount()):
                item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
                label = item.widget() if item else None
                if not isinstance(label, QLabel):
                    continue
                margins = label.contentsMargins()
                width = max(1, label.width() - margins.left() - margins.right() - 2 * label.margin())
                bounds = label.fontMetrics().boundingRect(
                    QRect(0, 0, width, 100000),
                    Qt.TextFlag.TextWordWrap | Qt.TextFlag.TextExpandTabs | Qt.TextFlag.TextShowMnemonic,
                    label.text(),
                )
                required = bounds.height() + margins.top() + margins.bottom() + 2 * label.margin()
                minimum = max(QFontMetrics(label.font()).height() if stacked else tokens.control_height, required)
                if label.minimumHeight() != minimum:
                    label.setMinimumHeight(minimum)

    def _format_combo(self, combo: QComboBox):
        if not hasattr(combo, '_lumen_original_min_width'):
            combo._lumen_original_min_width = combo.minimumWidth()
        minimum = max(combo._lumen_original_min_width, QFontMetrics(combo.font()).lineSpacing() *
                      (4 if combo.property('compactMediaControl') else 7))
        if combo.minimumWidth() != minimum:
            combo.setMinimumWidth(minimum)
        if combo.property('layoutTokensApplied'):
            self._refresh_combo_tip(combo)
            return
        combo.setProperty('layoutTokensApplied', True)
        # A descriptive selected item must not dictate the minimum width of
        # every tab.  The popup and tooltip retain the complete text.
        combo.setMinimumContentsLength(min(combo.minimumContentsLength() or 12, 12))
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        # Qt may retain its original content-based minimumSizeHint even after
        # changing SizeAdjustPolicy.  Ignore that stale hint, with an explicit
        # font-relative usable minimum instead of allowing it to force overflow.
        if not combo.property('fixedHeaderCombo'):
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        combo._lumen_original_tooltip = getattr(combo, '_translation_bindings', {}).get(
            'setToolTip', combo.toolTip())
        combo.installEventFilter(self)
        combo.currentTextChanged.connect(lambda *_: self._refresh_combo_tip(combo))
        # Model signals still run while callers block the combo's own signals
        # during list refresh.  Hover also reads the live current text, covering
        # a signal-blocked index change with no layout/model change at all.
        for signal in (combo.model().rowsInserted, combo.model().rowsRemoved,
                       combo.model().modelReset, combo.model().dataChanged):
            signal.connect(self.schedule)
        self._refresh_combo_tip(combo)

    @staticmethod
    def _refresh_combo_tip(combo: QComboBox):
        text = combo.currentText()
        original_tip = getattr(combo, '_translation_bindings', {}).get(
            'setToolTip', getattr(combo, '_lumen_original_tooltip', ''))
        if isinstance(original_tip, TranslatedText):
            original_tip = original_tip.render()
        tooltip = f'{text}\n\n{original_tip}' if original_tip and text else (text or original_tip)
        if combo.toolTip() != tooltip:
            # Composing the selected-item hint is presentation-only. Calling
            # the translated wrapper would discard its explicit source binding.
            QComboBox.setToolTip(combo, tooltip)

    @staticmethod
    def _enclosing_scroll(widget: QWidget):
        parent = widget.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                return parent
            parent = parent.parentWidget()
        return None

    @classmethod
    def _form_available_width(cls, form: QFormLayout):
        host = form.parentWidget()
        available = form.contentsRect().width()
        if available <= 0:
            available = host.contentsRect().width()
        scroll = cls._enclosing_scroll(host)
        if scroll is None or scroll.widget() is None:
            return available
        content = scroll.widget()
        if form.geometry().isValid() and host.isVisibleTo(content):
            left = host.mapTo(content, form.contentsRect().topLeft()).x()
            right = max(0, content.width() - left - form.contentsRect().width())
            return min(available, max(1, scroll.viewport().width() - left - right))

        # Hidden tab pages often retain their initial 640px geometry. Their
        # minimum sizes still contribute to QStackedWidget, so they must reflow
        # using the real scroll viewport before they have ever been selected.
        margins = form.contentsMargins()
        inset = margins.left() + margins.right()
        widget = host
        while widget is not None:
            margins = widget.contentsMargins()
            inset += margins.left() + margins.right()
            layout = widget.layout()
            if layout is not None and layout is not form:
                margins = layout.contentsMargins()
                inset += margins.left() + margins.right()
            if widget is content:
                break
            widget = widget.parentWidget()
        return min(available, max(1, scroll.viewport().width() - inset))

    @classmethod
    def _format_form(cls, form: QFormLayout, tokens: LayoutTokens):
        # Use the layout's own available width so nested forms and group boxes
        # respond to their actual inset instead of the main window's width.
        available = cls._form_available_width(form)
        widest_field = max((form.itemAt(row, QFormLayout.ItemRole.FieldRole).minimumSize().width()
                            for row in range(form.rowCount())
                            if form.itemAt(row, QFormLayout.ItemRole.LabelRole) is not None
                            and form.itemAt(row, QFormLayout.ItemRole.FieldRole) is not None), default=0)
        required = max(tokens.column_breakpoint, tokens.label_width + tokens.spacing + widest_field)
        stacked = available < required
        state = (tokens, stacked, form.rowCount())
        if getattr(form, '_lumen_layout_state', None) == state:
            return
        form._lumen_layout_state = state
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        form.setFormAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        if form.horizontalSpacing() != tokens.spacing:
            form.setHorizontalSpacing(tokens.spacing)
        if form.verticalSpacing() != tokens.spacing:
            form.setVerticalSpacing(tokens.spacing)
        wrap = (QFormLayout.RowWrapPolicy.WrapAllRows if stacked
                else QFormLayout.RowWrapPolicy.DontWrapRows)
        if form.rowWrapPolicy() != wrap:
            form.setRowWrapPolicy(wrap)

        for row in range(form.rowCount()):
            item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            label = item.widget() if item else None
            if not isinstance(label, QLabel):
                continue
            if not label.property('formLabel'):
                label.setProperty('formLabel', True)
                label.style().unpolish(label)
                label.style().polish(label)
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
            padding = 0 if stacked else tokens.spacing
            label.setContentsMargins(0, padding, 0, padding)
            label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
            minimum = 0 if stacked else tokens.label_width
            maximum = 16777215 if stacked else tokens.label_width
            if label.minimumWidth() != minimum:
                label.setMinimumWidth(minimum)
            if label.maximumWidth() != maximum:
                label.setMaximumWidth(maximum)
            # First-line text aligns with an editor's text. Long labels retain
            # QLabel's height-for-width and grow without moving that baseline.
            height = QFontMetrics(label.font()).lineSpacing() if stacked else tokens.control_height
            if label.minimumHeight() != height:
                label.setMinimumHeight(height)
        form.invalidate()


def apply_ui_layout_tokens(root: QWidget) -> None:
    """Apply once after building a window; safe to call again after new forms.

    Keep the operating system's UI font family and Qt's automatic CJK fallback.
    Point sizes respect display scaling; a larger app/user font is preserved.
    """
    controller = getattr(root, '_lumen_layout_controller', None)
    if controller is not None:
        controller.refresh()
        return
    font = QFont(root.font())
    if font.pointSizeF() <= 0:
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.GeneralFont)
    font = _resolve_native_ui_font(font)
    font.setPointSizeF(max(10.0, font.pointSizeF()))
    root.setFont(font)
    root._lumen_layout_controller = _FormLayoutController(root)
