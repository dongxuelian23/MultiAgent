"""Platform primitives for background workflow processes and file locking."""
from contextlib import contextmanager
import os
import subprocess

# Detached workers already have no console. Their non-interactive children
# need this flag explicitly, including cmd.exe used for .cmd launchers.
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    import msvcrt

    class _Overlapped(ctypes.Structure):
        _fields_ = [('Internal', ctypes.c_size_t), ('InternalHigh', ctypes.c_size_t),
                    ('Offset', wintypes.DWORD), ('OffsetHigh', wintypes.DWORD), ('hEvent', wintypes.HANDLE)]

    _kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    _lock = _kernel.LockFileEx
    _lock.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                      wintypes.DWORD, ctypes.POINTER(_Overlapped))
    _unlock = _kernel.UnlockFileEx
    _unlock.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
                        ctypes.POINTER(_Overlapped))
else:
    import fcntl


def claim(handle, blocking=True):
    """Wait in the OS, or raise BlockingIOError immediately when requested."""
    if os.name != 'nt':
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        return
    flags = 2 | (0 if blocking else 1)
    if not _lock(msvcrt.get_osfhandle(handle.fileno()), flags, 0, 1, 0, ctypes.byref(_Overlapped())):
        code = ctypes.get_last_error()
        if code == 33:
            raise BlockingIOError('file lock busy')
        raise ctypes.WinError(code)


def release(handle):
    if os.name != 'nt':
        fcntl.flock(handle, fcntl.LOCK_UN)
    elif not _unlock(msvcrt.get_osfhandle(handle.fileno()), 0, 1, 0, ctypes.byref(_Overlapped())):
        raise ctypes.WinError(ctypes.get_last_error())


@contextmanager
def exclusive(handle, blocking=True):
    claim(handle, blocking)
    try:
        yield
    finally:
        release(handle)


def contain_windows_worker():
    """Place this worker and all its future children in a kill-on-close Windows job.

    Only called in a freshly launched worker process. Its non-inheritable handle
    stays open until process exit, including forced TerminateProcess.
    """
    if os.name != 'nt':
        return
    class Limits(ctypes.Structure):
        _fields_ = [('PerProcessUserTimeLimit', ctypes.c_int64), ('PerJobUserTimeLimit', ctypes.c_int64),
                    ('LimitFlags', wintypes.DWORD), ('MinimumWorkingSetSize', ctypes.c_size_t),
                    ('MaximumWorkingSetSize', ctypes.c_size_t), ('ActiveProcessLimit', wintypes.DWORD),
                    ('Affinity', ctypes.c_size_t), ('PriorityClass', wintypes.DWORD),
                    ('SchedulingClass', wintypes.DWORD)]
    class Counters(ctypes.Structure):
        _fields_ = [(v, ctypes.c_uint64) for v in ('ReadOperationCount','WriteOperationCount',
                    'OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount')]
    class Extended(ctypes.Structure):
        _fields_ = [('BasicLimitInformation', Limits), ('IoInfo', Counters),
                    ('ProcessMemoryLimit', ctypes.c_size_t), ('JobMemoryLimit', ctypes.c_size_t),
                    ('PeakProcessMemoryUsed', ctypes.c_size_t), ('PeakJobMemoryUsed', ctypes.c_size_t)]
    _kernel.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    _kernel.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel.GetCurrentProcess.restype = wintypes.HANDLE
    _kernel.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    _kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    job = _kernel.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    info = Extended()
    info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (_kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            and _kernel.AssignProcessToJobObject(job, _kernel.GetCurrentProcess())):
        code = ctypes.get_last_error()
        _kernel.CloseHandle(job)
        raise ctypes.WinError(code)
    return job
