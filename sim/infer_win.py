"""Run microduck_rl's scripts/infer_policy.py natively on Windows.

The official script reads keys from a Unix terminal (termios/tty). This wrapper
stubs those modules and swaps TerminalInput for a msvcrt-based reader with the same
interface. Keys are typed in the console
window, exactly as on Linux.

    python infer_win.py --walking policies\\alpha_walking.onnx --new-cmd-obs
"""
import argparse
import importlib.util
import math
import msvcrt
import os
import queue
import sys
import threading
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.join(HERE, "microduck_rl_production")
DEFAULT_POLICIES = {
    "walking": "alpha_walking.onnx",
    "standing": "alpha_stand.onnx",
    "sitstand": "alpha_sitstand.onnx",
    "ground-pick": "alpha_ground_pick.onnx",
    "kick-left": "ball_kick_left.onnx",
    "kick-right": "ball_kick_right.onnx",
    "roulade": "roulade.onnx",
}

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


def configure_running_timing(mod, *, fixed_motor_delay=True):
    """Use the previous control step's joint velocity, with an optional fixed motor lag."""

    class DelayedJointVelocityPolicy(mod.PolicyInference):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if fixed_motor_delay and (self.bam_ctrl is None or self.use_delay):
                raise ValueError("Running timing requires BAM and its own motor delay.")
            self._joint_velocity_time = None
            self._previous_joint_velocity = None

        def get_joint_vel(self):
            # Debug and CSV logging may read observations again in the same step.
            if self._joint_velocity_time != self.data.time:
                current = super().get_joint_vel()
                self._delayed_joint_velocity = (
                    current if self._previous_joint_velocity is None
                    else self._previous_joint_velocity
                )
                self._previous_joint_velocity = current
                self._joint_velocity_time = self.data.time
            return self._delayed_joint_velocity

    if fixed_motor_delay:
        # Reuse the production runner's physics-step buffer with a fixed 25 ms lag.
        mod.BAM_DELAY_MIN_LAG = mod.BAM_DELAY_MAX_LAG = 5
    mod.PolicyInference = DelayedJointVelocityPolicy


def configure_pivot(mod):
    """Use world position to steer the history policy through its roll/pitch rate inputs."""
    import numpy as np

    class PivotPolicy(mod.PolicyInference):
        center = None
        sample_time = None
        direction = 0
        mirrored = False
        # Reflect both five-joint legs and head yaw/roll about the sagittal plane.
        order = [10, 11, 12, 13, 14, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4]
        signs = np.array([-1]*5 + [1, 1, -1, -1, 1] + [-1]*5, dtype=np.float32)

        def reflect(self, obs):
            obs[..., [0, 2, 4, 52, 53, 56, 57, 59, 61, 63]] *= -1
            for i in (6, 21, 36):
                block = obs[..., i:i+15]
                block[...] = block[..., self.order] * self.signs

        def infer(self):
            # Use the more stable left spin in either direction. Keep that
            # convention through braking and transform history on a sign change.
            yaw = self.vel_cmd[2]
            if yaw and (yaw < 0) != self.mirrored:
                self.mirrored = yaw < 0
                if self._frames is not None:
                    self.reflect(self._frames)
            action = super().infer()
            if self.mirrored:
                action = action[self.order] * self.signs
                self.last_action = action.copy()
            return action

        def get_observations(self):
            obs = self.corrected_observations()
            if self.mirrored:
                self.reflect(obs)
            return obs

        def corrected_observations(self):
            obs = super().get_observations()
            yaw = self.vel_cmd[2]
            if abs(yaw) < 15 or np.any(self.vel_cmd[:2]):
                self.center = None
                return obs
            pos = self.data.qpos[:2]
            direction = np.sign(yaw)
            if self.center is None or self.direction != direction or self.data.time < self.sample_time:
                self.center = pos.copy()
                self.reference = pos.copy()
                self.direction = direction
            if self.sample_time != self.data.time:
                self.center += 0.075 * (pos - self.center)
                self.sample_time = self.data.time
            error = self.reference - self.center
            w, x, y, z = self.data.qpos[3:7]
            heading = math.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
            # Phase lead accounts for the policy history and physical servo response.
            phase = heading + direction * (3 * math.pi / 4)
            a, b = math.cos(phase), math.sin(phase)
            local = np.array([a*error[0] + b*error[1], -b*error[0] + a*error[1]])
            obs[:2] += direction * local * 0.75 / max(0.35, np.linalg.norm(error))
            return obs

    mod.PolicyInference = PivotPolicy


def default_policy_args(args):
    """Use the trained walker when available and supply compatible bundled policies."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for slot in DEFAULT_POLICIES.keys() | {"sit", "slope"}:
        flags = ("--standing", "-s") if slot == "standing" else (f"--{slot}",)
        parser.add_argument(*flags, dest=slot)
    overrides = vars(parser.parse_known_args(args)[0])
    custom_policy = any(overrides.values())
    trained_walker = os.path.join(HERE, "policies", "walk50-rough.onnx")
    if not custom_policy and "--roller" not in args and os.path.isfile(trained_walker):
        defaults = [
            "--walking", trained_walker,
            "--scene", "src/mjlab_microduck/robot/microduck/scene_walk.xml",
        ]
        timing_flags = {"--running-timing", "--joint-velocity-lag", "--delay", "--no-bam", "--no-bam-delay"}
        if timing_flags.isdisjoint(arg.partition("=")[0] for arg in args):
            defaults.append("--running-timing")
        return defaults
    if custom_policy and "--help" not in args and "-h" not in args:
        import onnxruntime as ort

        config = ort.SessionOptions()
        config.intra_op_num_threads = 1
        for path in filter(None, overrides.values()):
            session = ort.InferenceSession(path, config, providers=["CPUExecutionProvider"])
            if session.get_outputs()[0].shape[-1] == 15:
                return []

    return [
        token
        for slot, filename in DEFAULT_POLICIES.items()
        if not overrides[slot]
        for token in (f"--{slot}", os.path.join(HERE, "policies", filename))
    ]


def main():
    # Resolve policy paths against the caller's directory before we chdir: the
    # official script opens its scene XMLs relative to the microduck_rl root.
    args = sys.argv[1:]
    pivot = bool(args and args[0].lower() == "pivot-turn")
    if args and args[0].lower() in {"fast-turn", "max-turn", "pivot-turn"}:
        preset = args[0].lower()
        max_turn = {"fast-turn": "10.25", "max-turn": "19", "pivot-turn": "16"}[preset]
        if pivot:
            preset = "turn-pivot-50"
        args = [
            "--scene", "src/mjlab_microduck/robot/microduck/scene_walk.xml",
            "--walking", os.path.join(HERE, "policies", f"{preset}.onnx"),
            "--new-cmd-obs", "--joint-velocity-lag", "--max-turn-speed", max_turn,
            *args[1:],
        ]
    if "--default-policies" in args:
        args.remove("--default-policies")
        args = default_policy_args(args) + ["--new-cmd-obs", *args]
    for index, arg in enumerate(args):
        if arg.lower().endswith(".onnx"):
            option, equals, path = arg.partition("=") if arg.startswith("-") else ("", "", arg)
            args[index] = option + equals + os.path.abspath(path)
    if not os.path.isdir(RL):
        raise SystemExit("Production simulator files are missing. Run sim\\setup_windows.ps1.")
    os.chdir(RL)
    sys.path.insert(0, os.path.join(RL, "src"))
    spec = importlib.util.spec_from_file_location("infer_policy", os.path.join(RL, "scripts", "infer_policy.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.TerminalInput = WindowsInput
    running_timing = "--running-timing" in args
    joint_velocity_lag = "--joint-velocity-lag" in args
    if running_timing:
        args.remove("--running-timing")
        if "--no-bam-delay" in args:
            raise SystemExit("--running-timing requires the BAM command delay.")
    if joint_velocity_lag:
        args.remove("--joint-velocity-lag")
    if running_timing or joint_velocity_lag:
        configure_running_timing(mod, fixed_motor_delay=running_timing)
    if pivot:
        configure_pivot(mod)
    sys.argv = ["infer_policy.py", *args]
    mod.main()


if __name__ == "__main__":
    main()
