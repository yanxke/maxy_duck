"""Run microduck_rl's scripts/infer_policy.py natively on Windows.

The official script reads keys from a Unix terminal (termios/tty). This wrapper
stubs those modules, swaps TerminalInput for a msvcrt-based reader with the same
interface, and runs the script's main() unchanged. Keys are typed in the console
window, exactly as on Linux.

    python infer_win.py --walking policies\\alpha_walking.onnx --new-cmd-obs
"""
import importlib.util
import msvcrt
import os
import queue
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.join(HERE, "microduck_rl")

# termios/tty only exist on Unix; infer_policy imports them at module level but
# only uses them inside TerminalInput, which is replaced below.
sys.modules.setdefault("termios", types.ModuleType("termios"))
sys.modules.setdefault("tty", types.ModuleType("tty"))


class WindowsInput:
    """Drop-in for infer_policy.TerminalInput, reading the console with msvcrt."""

    _ARROWS = {"H": "up", "P": "down", "M": "right", "K": "left"}

    def __init__(self):
        self._queue = queue.Queue()
        self._stop = threading.Event()
        self.enabled = sys.stdin is not None and sys.stdin.isatty()

    def __enter__(self):
        if not self.enabled:
            print("WARNING: no console attached — keyboard control disabled")
            return self
        threading.Thread(target=self._reader, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._stop.set()

    def _reader(self):
        while not self._stop.is_set():
            if not msvcrt.kbhit():
                time.sleep(0.01)
                continue
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):  # arrow / function key prefix
                name = self._ARROWS.get(msvcrt.getwch())
                if name:
                    self._queue.put(name)
                continue
            if ch == "\x03":  # Ctrl+C
                self._queue.put("q")
                continue
            self._queue.put(ch.lower() if ch.isalpha() else ch)

    def get_keys(self):
        keys = []
        while True:
            try:
                keys.append(self._queue.get_nowait())
            except queue.Empty:
                return keys


def main():
    # Resolve policy paths against the caller's directory before we chdir: the
    # official script opens its scene XMLs relative to the microduck_rl root.
    args = [os.path.abspath(a) if a.lower().endswith(".onnx") else a for a in sys.argv[1:]]
    os.chdir(RL)
    spec = importlib.util.spec_from_file_location("infer_policy", os.path.join(RL, "scripts", "infer_policy.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.TerminalInput = WindowsInput
    sys.argv = ["infer_policy.py", *args]
    mod.main()


if __name__ == "__main__":
    main()
