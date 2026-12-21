"""Settings of the running process."""
from __future__ import annotations

import sys


def no_power_throttling() -> bool:
    """Windows 11 may run a process without a foreground window in its efficiency mode (EcoQoS: low clock,
    E-cores), which made timings several times slower and erratic on the laptop. Opt this process out;
    no system setting changes. Returns whether it worked (False elsewhere)."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = State(1, 0x1, 0)  # PROCESS_POWER_THROTTLING_EXECUTION_SPEED controlled, and off
    return bool(k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state)))
