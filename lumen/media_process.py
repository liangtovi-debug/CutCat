"""Launch media helpers without creating console windows for a Windows GUI.

Only callers in our media pipeline opt in. No global subprocess patch, shell,
or modification of DLL search state, process groups, or pipe ownership.
"""
import subprocess as _stdlib
import sys
import time

_REAL_POPEN = _stdlib.Popen
_REAL_RUN = _stdlib.run

# Media helpers run headless with redirected pipes; on Windows always suppress
# transient console windows so frozen GUI apps (runw.exe) never flash cmd boxes
# during scrubbing, quick preview, thumbnails, or background probes.
_NO_WINDOW = getattr(_stdlib, 'CREATE_NO_WINDOW', 0)
_EXPLICIT_CONSOLE = (getattr(_stdlib, 'CREATE_NEW_CONSOLE', 0)
                     | getattr(_stdlib, 'DETACHED_PROCESS', 0))


def _options(kwargs):
    if _NO_WINDOW:
        flags = kwargs.get('creationflags', 0)
        if not flags & _EXPLICIT_CONSOLE:
            kwargs['creationflags'] = flags | _NO_WINDOW
            if 'startupinfo' not in kwargs and hasattr(_stdlib, 'STARTUPINFO'):
                si = _stdlib.STARTUPINFO()
                si.dwFlags |= getattr(_stdlib, 'STARTF_USESHOWWINDOW', 0)
                si.wShowWindow = getattr(_stdlib, 'SW_HIDE', 0)
                kwargs['startupinfo'] = si
    if (kwargs.get('text') or kwargs.get('universal_newlines')) and 'encoding' not in kwargs:
        kwargs['encoding'] = 'utf-8'
        kwargs.setdefault('errors', 'replace')
    return kwargs


def Popen(*args, **kwargs):
    # Test doubles and embedded callers may replace stdlib Popen with a small
    # typed fake that intentionally does not accept Windows creation flags.
    options = _options(kwargs) if _stdlib.Popen is _REAL_POPEN else kwargs
    return _stdlib.Popen(*args, **options)


def run(*args, **kwargs):
    options = _options(kwargs) if _stdlib.run is _REAL_RUN else kwargs
    return _stdlib.run(*args, **options)


def terminate_process_tree(process, *, timeout=3):
    """Terminate a media helper and any Windows shim child processes without console flashes."""
    if process is None or process.poll() is not None:
        return
    if sys.platform == 'win32':
        try:
            run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                stdout=_stdlib.DEVNULL, stderr=_stdlib.DEVNULL, timeout=5)
        except Exception:
            pass
    if process.poll() is None:
        try:
            process.terminate()
            process.wait(timeout=timeout)
        except Exception:
            try:
                process.kill()
                process.wait(timeout=timeout)
            except Exception:
                pass
    else:
        try:
            process.wait(timeout=timeout)
        except Exception:
            pass


def run_cancellable(args, *, check_cancel, timeout, capture_output=False, check=False, **options):
    """Run a bounded media probe, reaping the child on timeout or cancellation."""
    check_cancel()
    if capture_output:
        options.update(stdout=_stdlib.PIPE, stderr=_stdlib.PIPE)
    options.setdefault('stdin', _stdlib.DEVNULL)
    deadline = time.monotonic() + timeout
    with Popen(args, **options) as child:
        try:
            while True:
                check_cancel()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _stdlib.TimeoutExpired(args, timeout)
                try:
                    output, errors = child.communicate(timeout=min(remaining, .05))
                    break
                except _stdlib.TimeoutExpired:
                    continue
            check_cancel()
        except BaseException:
            terminate_process_tree(child)
            try:
                child.communicate(timeout=2)
            except Exception:
                pass
            raise
    result = _stdlib.CompletedProcess(args, child.returncode, output, errors)
    if check:
        result.check_returncode()
    return result


def __getattr__(name):
    return getattr(_stdlib, name)
