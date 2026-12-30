from __future__ import annotations
import os
import sys
from pathlib import Path

def configure_vision_workers():
    """Set OpenCV parallelism once, before creating any editor workers."""
    if sys.platform != 'win32' or (os.cpu_count() or 1)<12:
        return
    try:
        import cv2
    except (ImportError, OSError):
        return
    if cv2.getNumThreads()>4:
        cv2.setNumThreads(4)


def configure_qt_platform_environment(argv=None):
    """Configure Qt Cocoa accessibility before QApplication is constructed.

    The Cocoa bridge can crash when an external accessibility observer rapidly
    inspects a window while Qt replaces child widgets.  macOS therefore uses a
    conservative safe default.  Users who require VoiceOver can opt back in
    with ``CUTCAT_ENABLE_NATIVE_ACCESSIBILITY=1``.  The explicit
    ``--lumen-cua-safe`` switch and disable variable remain accepted for QA.
    """
    if sys.platform != 'darwin':
        return False
    args = tuple(argv or ())
    if os.environ.get('CUTCAT_ENABLE_NATIVE_ACCESSIBILITY') == '1':
        os.environ['QT_ACCESSIBILITY'] = '1'
        return False
    if ('--lumen-cua-safe' in args or
            os.environ.get('CUTCAT_DISABLE_NATIVE_ACCESSIBILITY') == '1' or
            os.environ.get('QT_ACCESSIBILITY') != '0'):
        os.environ['QT_ACCESSIBILITY'] = '0'
    return True


def configure_qt_accessibility_bridge(app):
    """Keep Qt's Cocoa accessibility bridge inactive in crash-safe mode.

    ``QT_ACCESSIBILITY=0`` prevents Qt from loading its accessibility plugin,
    but Cocoa can still activate the bridge when an external AX observer
    inspects a live window.  On the affected Qt 6.8 Cocoa builds that can race
    with widget replacement and crash in ``NSAccessibility``.  Explicitly
    deactivating QAccessible closes that remaining path.  VoiceOver users can
    opt in through ``CUTCAT_ENABLE_NATIVE_ACCESSIBILITY=1``.
    """
    if sys.platform != 'darwin' or os.environ.get('CUTCAT_ENABLE_NATIVE_ACCESSIBILITY') == '1':
        return False
    try:
        from PySide6.QtGui import QAccessible
        QAccessible.setActive(False)
    except (ImportError, AttributeError, RuntimeError):
        return False
    return True


def install_cocoa_safe_event_filter(app):
    """Prevent Qt's Cocoa AX bridge from observing enabled-state churn.

    On the affected Qt 6.8 arm64 build, an external AX observer can turn the
    bridge back on after startup.  The resulting ``QWidget::changeEvent`` for
    an ``EnabledChange`` may call ``NSAccessibilityPostNotification`` with a
    stale Objective-C object while a panel is being rebuilt.  Safe mode keeps
    the ordinary widget state change and suppresses only that notification
    event path.  Native accessibility opt-in leaves Qt untouched.
    """
    if sys.platform != 'darwin' or os.environ.get('CUTCAT_ENABLE_NATIVE_ACCESSIBILITY') == '1':
        return None
    try:
        from PySide6.QtCore import QEvent
        from PySide6.QtWidgets import QApplication
    except (ImportError, AttributeError):
        return None

    class _CocoaSafeApplication(QApplication):
        def notify(self, receiver, event):  # noqa: N802 - Qt virtual method
            if event.type() == QEvent.Type.EnabledChange:
                # Qt has already updated the enabled flag before posting this
                # event.  Returning True skips QWidget::changeEvent, the only
                # path that posts the unstable Cocoa AX notification.
                return True
            return super().notify(receiver, event)

    if not isinstance(app, _CocoaSafeApplication):
        # The application object must be created with this class, so this is a
        # diagnostic hook for callers and tests rather than a late replacement.
        return False
    return True


def cocoa_application_class():
    """Return a QApplication subclass for macOS crash-safe mode."""
    if sys.platform != 'darwin' or os.environ.get('CUTCAT_ENABLE_NATIVE_ACCESSIBILITY') == '1':
        return None
    try:
        from PySide6.QtCore import QEvent
        from PySide6.QtWidgets import QApplication
    except (ImportError, AttributeError):
        return None

    class _CocoaSafeApplication(QApplication):
        def notify(self, receiver, event):  # noqa: N802 - Qt virtual method
            if event.type() == QEvent.Type.EnabledChange:
                return True
            return super().notify(receiver, event)

    return _CocoaSafeApplication


def main(argv=None):
    args = list(argv or sys.argv)
    if len(args) == 3 and args[1] == '--lumen-measured-pulse' and sys.platform == 'darwin':
        from .rhythm_worker import isolated_main
        return isolated_main(args[2:])
    if len(args) == 3 and args[1] == '--lumen-public-music':
        from .audio_music_worker import main as worker_main
        return worker_main(args[2:])
    if len(args) == 4 and args[1] == '--lumen-tts-worker':
        from .tts_worker import main as worker_main
        return worker_main(args[2:])
    if len(args) == 4 and args[1] == '--lumen-search-worker':
        from .semantic_search_worker import main as worker_main
        return worker_main(args[2:])
    if len(args) == 3 and args[1] == '--lumen-self-test':
        from .self_test import run
        try:
            return run(args[2])
        except Exception as exc:
            # run() records the failure in the requested output directory. Keep
            # unattended windowed builds out of the bootloader's exception dialog.
            if sys.stderr is not None:
                print(f'Native self-test failed: {exc}', file=sys.stderr)
            return 1
    if args[1:2] == ['--lumen-runtime-check']:
        import json
        from dataclasses import asdict
        from .render_runtime import check_render_runtime
        if len(args) != 2:
            print(json.dumps({'error': 'Usage: CutCat --lumen-runtime-check'}, ensure_ascii=True))
            return 2
        try:
            report = check_render_runtime()
        except (ValueError, OSError) as exc:
            print(json.dumps({'error': str(exc)}, ensure_ascii=True))
            return 2
        h264_listed = not report.missing_tools and not report.missing_for_h264
        print(json.dumps({'h264_components_listed': h264_listed, **asdict(report)}, ensure_ascii=True))
        return 0 if h264_listed else 2
    from .branding import display_name
    # Must run before importing/constructing QApplication.  macOS defaults to
    # the safe bridge-off mode, with an explicit environment opt-in for users
    # who require native VoiceOver support.
    configure_qt_platform_environment(args[1:])
    from PySide6.QtWidgets import QApplication, QMessageBox
    from PySide6.QtGui import QIcon
    qt_args = [arg for arg in (argv or sys.argv) if arg != '--lumen-cua-safe']
    safe_app_class = cocoa_application_class()
    app = (safe_app_class or QApplication)(qt_args)
    configure_qt_accessibility_bridge(app)
    # Validate the packaged caption runtime before single-instance routing.
    # A secondary launch must still report a broken installation instead of
    # silently returning success because another process owns the lock.
    from .caption_runtime import CaptionRuntimeError, require_capability
    try:
        require_capability()
    except CaptionRuntimeError as error:
        QMessageBox.critical(None, display_name(), str(error))
        return 2
    instance_guard = None
    if os.environ.get('CUTCAT_ALLOW_MULTI_INSTANCE') != '1':
        from .single_instance import SingleInstanceGuard
        instance_guard = SingleInstanceGuard()
        if not instance_guard.acquire(activate_payload={'action': 'activate', 'args': args[1:]}):
            return 0
    configure_vision_workers()
    from .ui import MainWindow
    app.setWindowIcon(QIcon(str(Path(__file__).resolve().parent / 'assets' / 'app' / 'cutcat.png')))
    app.setApplicationName('Lumen Edit')
    app.setApplicationDisplayName(display_name())
    app.setOrganizationName('LumenEditPrototype')
    from .ui_project_tabs import project_tab_host
    window = project_tab_host(MainWindow())
    if instance_guard is not None:
        instance_guard.attach_window(window)
        app.aboutToQuit.connect(instance_guard.release)
    app.setApplicationDisplayName(display_name())
    window.show()
    if os.environ.get('CUTCAT_SKIP_PROJECT_MANAGER') != '1':
        cli_project = next((a for a in args[1:] if a.lower().endswith('.lumen') and Path(a).is_file()), None)
        from PySide6.QtCore import QTimer
        if cli_project:
            QTimer.singleShot(0, lambda p=cli_project: window.original.open_project_path(p, confirm_discard=False))
        elif hasattr(window, 'original'):
            QTimer.singleShot(0, window.original.open_project_manager_on_launch)
    return app.exec()

if __name__ == '__main__':
    raise SystemExit(main())
