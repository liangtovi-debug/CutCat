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


def cocoa_application_class():
    """Return a QApplication subclass for macOS crash-safe mode."""
    if sys.platform != 'darwin' or os.environ.get('CUTCAT_ENABLE_NATIVE_ACCESSIBILITY') == '1':
        return None
    try:
        from PySide6.QtCore import QEvent
        from PySide6.QtWidgets import QApplication
    except (ImportError, AttributeError):
        return None

    # A few embedding/test hosts replace QApplication with a factory function
    # while exercising the entry point.  The Cocoa guard is only meaningful
    # with the real Qt class, so fall back to that host-provided application
    # factory instead of trying to subclass a non-type.
    try:
        class _CocoaSafeApplication(QApplication):
            def notify(self, receiver, event):  # noqa: N802 - Qt virtual method
                # Qt's Cocoa bridge posts an unstable AX notification from the
                # enabled-state change path for several widget wrappers.  In
                # the crash-safe mode the accessibility bridge is intentionally
                # inactive, so do not dispatch this event into Qt's Cocoa wrapper.
                # The enabled property is already updated by the caller and the
                # editor does not depend on the widget's changeEvent side effects.
                if event.type() == QEvent.Type.EnabledChange:
                    return True
                return super().notify(receiver, event)
    except TypeError:
        return None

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
    if args[1:2] == ['--install-desktop']:
        import json
        from dataclasses import asdict
        from .windows_desktop_installer import install_desktop_integration
        receipt = install_desktop_integration(sys.executable)
        print(json.dumps(asdict(receipt), ensure_ascii=True))
        return 0 if receipt.installed else 1
    if args[1:2] == ['--uninstall-desktop']:
        import json
        from .windows_desktop_installer import unregister_lumen_file_association
        ok = unregister_lumen_file_association()
        print(json.dumps({'uninstalled': bool(ok)}, ensure_ascii=True))
        return 0 if ok else 1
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
    from .crash_diagnostics import install_crash_handlers, mark_clean_shutdown, consume_pending_crash_notice
    install_crash_handlers()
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
    app.setApplicationName('CutCat Studio')
    app.setApplicationDisplayName(display_name())
    app.setOrganizationName('LumenEditPrototype')
    from .ui_project_tabs import project_tab_host
    window = project_tab_host(MainWindow())
    if instance_guard is not None:
        instance_guard.attach_window(window)
        app.aboutToQuit.connect(instance_guard.release)
    app.aboutToQuit.connect(mark_clean_shutdown)
    app.setApplicationDisplayName(display_name())
    window.show()
    prior_crash = consume_pending_crash_notice()
    if prior_crash and os.environ.get('CUTCAT_SKIP_CRASH_PROMPT') != '1':
        from PySide6.QtCore import QTimer
        QTimer.singleShot(450, lambda n=prior_crash: window.original.open_stability_diagnostics_dialog(2, prior_crash_notice=n))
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
