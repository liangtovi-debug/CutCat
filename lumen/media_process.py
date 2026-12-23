"""Launch media helpers without creating console windows for a Windows GUI.

Only callers in our media pipeline opt in. No global subprocess patch, shell,
or modification of DLL search state or pipe ownership.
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


if sys.platform == 'win32':
    import ctypes
    from ctypes import wintypes

    class _JobAccounting(ctypes.Structure):
        # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
        _fields_ = [('times', ctypes.c_int64 * 4),
                    ('page_faults', wintypes.DWORD), ('total', wintypes.DWORD),
                    ('active', wintypes.DWORD), ('terminated', wintypes.DWORD)]

    _kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    _kernel.CreateJobObjectW.argtypes = (wintypes.LPVOID, wintypes.LPCWSTR)
    _kernel.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _kernel.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _kernel.QueryInformationJobObject.argtypes = (
        wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID)
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)


class EncoderJob:
    """Own just this encode, including any FFmpeg spawned by a Windows shim."""

    def __enter__(self):
        self.process = None
        self.assigned = False
        self.handle = _kernel.CreateJobObjectW(None, None) if sys.platform == 'win32' else None
        return self

    def watch(self, process):
        self.process = process
        # PID snapshots can miss a child starting while the launcher is killed.
        # Use the new launcher's own handle and a private, unnamed job instead.
        handle = getattr(process, '_handle', None)
        if self.handle and handle and isinstance(process, _REAL_POPEN):
            self.assigned = _kernel.AssignProcessToJobObject(self.handle, int(handle))
        return process

    def _active(self):
        info = _JobAccounting()
        if _kernel.QueryInformationJobObject(
                self.handle, 1, ctypes.byref(info), ctypes.sizeof(info), None):
            return info.active
        return None

    def __exit__(self, *exc):
        try:
            if self.process is None:
                return
            if self.assigned and (self.process.poll() is None or self._active()):
                if _kernel.TerminateJobObject(self.handle, 1):
                    self.process.wait()
                    # Termination is asynchronous for descendants. Do not let
                    # the caller unlink their staging files while still active.
                    while self._active():
                        time.sleep(.01)
                    return
            # Non-Windows, embedded launchers or nested job restrictions.
            if self.process.poll() is None:
                terminate_process_tree(self.process, timeout=3)
        finally:
            if self.handle:
                _kernel.CloseHandle(self.handle)


def terminate_process_tree(process, *, timeout=3):
    """Stop an owned media helper and reap it before callers remove its files."""
    if process is None or process.poll() is not None:
        return
    if sys.platform == 'win32' and getattr(process, 'pid', None) is not None:
        try:
            run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                stdout=_stdlib.DEVNULL, stderr=_stdlib.DEVNULL, timeout=5)
        except (OSError, _stdlib.SubprocessError):
            pass
    if process.poll() is not None:
        process.wait()
        return
    try:
        process.terminate()
        process.wait(timeout=timeout)
        return
    except (OSError, _stdlib.TimeoutExpired):
        pass
    # The timeout is the graceful-stop budget. After a forced kill, a second
    # timed wait can expire before Windows releases the progress file. Always
    # collect the exit status before returning ownership to the caller.
    if process.poll() is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    process.wait()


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
