"""Fine-tune the 15-actuator MicroDuck for fast in-place turns and stable stops."""

import argparse
import math
import os
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from mjlab.managers import RewardTermCfg
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab_microduck.checkpoints import consume_init_flag, install_init_checkpoint_patch
from mjlab_microduck.tasks.mdp import (
    VelocityCommandCommandOnly,
    VelocityCommandCommandOnlyCfg,
)
from mjlab_microduck.tasks.microduck_velstand_env_cfg import (
    _collapse_curricula_to_final,
)

TASK = "Mjlab-Velocity-Flat-MicroDuck"


class TurnDrillCommand(VelocityCommandCommandOnly):
    """Alternate rests with sustained turns in either direction."""

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        n = len(env_ids)
        # The command manager resets this counter to zero at the start of each episode.
        turning = self.command_counter[env_ids] % 2 == 1
        max_yaw = self.cfg.ranges.ang_vel_z[1]
        sample = torch.rand((4, n), device=self.device)
        direction = torch.where(sample[0] < 0.5, -1.0, 1.0)
        magnitude = max_yaw * (0.6 + 0.4 * sample[1])
        magnitude = torch.where(sample[2] < 0.25, max_yaw, magnitude)
        self.is_standing_env[env_ids] = ~turning
        self.vel_command_b[env_ids, :2] = 0.0
        self.vel_command_b[env_ids, 2] = torch.where(turning, direction * magnitude, 0.0)
        self.vel_command_w[env_ids] = self.vel_command_b[env_ids]
        hold = 6.5 + (8.0 if self.cfg.long_turns else 2.0) * sample[3]
        self.time_left[env_ids] = torch.where(turning, hold, 1.5 + 1.5 * sample[3])


@dataclass(kw_only=True)
class TurnDrillCommandCfg(VelocityCommandCommandOnlyCfg):
    long_turns: bool = False

    def build(self, env):
        return TurnDrillCommand(self, env)


def directed_yaw(env):
    target = env.command_manager.get_command("twist")[:, 2]
    yaw = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    return torch.minimum(yaw * target.sign(), target.abs())


def stop_residual(env):
    target = env.command_manager.get_command("twist")[:, 2]
    data = env.scene["robot"].data
    residual = data.root_link_ang_vel_b[:, 2].square() + 4 * data.root_link_lin_vel_b[:, :2].square().sum(dim=1)
    return torch.where(target.abs() < 0.05, residual, 0.0)


def excessive_tilt(env, turn_degrees=15.0):
    upright = -env.scene["robot"].data.projected_gravity_b[:, 2]
    turning = env.command_manager.get_command("twist")[:, 2].abs() > 0.05
    limit = torch.where(turning, math.cos(math.radians(turn_degrees)), math.cos(math.radians(15)))
    return (limit - upright).relu()


def orbit_center(env):
    """Allow motion inside a small disk while rewarding a stationary pivot."""
    xy = env.scene["robot"].data.root_link_pos_w[:, :2]
    resting = env.command_manager.get_command("twist")[:, 2].abs() < 0.05
    if not hasattr(env, "_spin_anchor"):
        env._spin_anchor = xy.clone()
    reset = resting | (env.episode_length_buf <= 1)
    env._spin_anchor.copy_(torch.where(reset[:, None], xy, env._spin_anchor))
    distance = torch.linalg.vector_norm(xy - env._spin_anchor, dim=1)
    return torch.exp(-((distance - 0.06).relu() / 0.18).square()) * (~resting)


def steady_center(env):
    """Reward a stationary orbit center, with no penalty for cyclic trunk motion."""
    xy = env.scene["robot"].data.root_link_pos_w[:, :2]
    turning = env.command_manager.get_command("twist")[:, 2].abs() > 0.05
    if not hasattr(env, "_pivot_xy"):
        env._pivot_xy = xy.clone()
        env._pivot_start = xy.clone()
        env._pivot_slow = xy.clone()
        env._pivot_time = torch.zeros_like(xy[:, 0])
    reset = ~turning | (env.episode_length_buf <= 1)
    env._pivot_time.add_(env.step_dt).masked_fill_(reset, 0)
    center = env._pivot_xy
    center.lerp_(xy, 1 - math.exp(-env.step_dt / 0.45))
    center.copy_(torch.where(reset[:, None], xy, center))
    # Allow the pivot to settle during spin-up, then keep the reference fixed.
    starting = env._pivot_time < 1.5
    env._pivot_start.copy_(torch.where(starting[:, None], center, env._pivot_start))
    slow = env._pivot_slow
    slow.lerp_(center, 1 - math.exp(-env.step_dt / 1.0))
    slow.copy_(torch.where(starting[:, None], center, slow))
    # The lag term still supplies a local signal far from the starting pivot.
    displacement = (center - env._pivot_start).square().sum(1)
    lag = (center - slow).square().sum(1)
    return (~starting) * (0.55 / (1 + displacement / 0.06**2) + 0.45 / (1 + lag / 0.022**2))


def coast_to_stop(env):
    resting = env.command_manager.get_command("twist")[:, 2].abs() < 0.05
    if not hasattr(env, "_brake_time"):
        env._brake_time = torch.zeros_like(resting, dtype=torch.float32)
    env._brake_time.masked_fill_(~resting | (env.episode_length_buf <= 1), 0.0)
    env._brake_time.add_(env.step_dt)
    return braking_cost(env) * (env._brake_time / 1.25).clamp(max=1.0)


def sustained_spin(env, threshold=10.0, track_heading=False):
    """Reward filtered rotation around world vertical."""
    target = env.command_manager.get_command("twist")[:, 2]
    data = env.scene["robot"].data
    if track_heading:
        # Measure the same ground-plane angle as the five-second benchmark.
        w, x, y, z = data.root_link_quat_w.unbind(dim=1)
        angle = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        delta = angle - getattr(env, "_last_spin_angle", angle)
        env._last_spin_angle = angle
        yaw = torch.atan2(delta.sin(), delta.cos()) * target.sign() / env.step_dt
        yaw.masked_fill_(env.episode_length_buf <= 1, 0.0)
    else:
        yaw = data.root_link_ang_vel_w[:, 2] * target.sign()
    if not hasattr(env, "_spin_mean"):
        env._spin_mean = torch.zeros_like(yaw)
    mean = env._spin_mean
    mean.masked_fill_((target == 0) | (env.episode_length_buf <= 1), 0.0)
    mean.lerp_(yaw, 1 - math.exp(-env.step_dt / 0.25))
    return (torch.minimum(mean, target.abs()) - threshold).relu()


def braking_cost(env):
    """Preserve precise stopping near rest, limit the cost of initial momentum."""
    target = env.command_manager.get_command("twist")[:, 2]
    data = env.scene["robot"].data
    speed = data.root_link_ang_vel_b[:, 2].abs()
    residual = speed.square() - (speed - 3.0).relu().square()
    residual += 4 * data.root_link_lin_vel_b[:, :2].square().sum(dim=1)
    return torch.where(target.abs() < 0.05, residual, 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--yaw-rate", type=float, default=3.5)
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=250)
    parser.add_argument("--name", default="fast-turn")
    parser.add_argument("--turn-drills", action="store_true", help="Train alternating stops and sustained high-rate turns")
    parser.add_argument(
        "--prioritize-turn-rate", action="store_true",
        help="Reward faster turning without the walking gait's airtime target",
    )
    parser.add_argument("--foot-clearance-target", type=float, help="Desired swing height in meters for the foot-lift rewards")
    parser.add_argument("--action-rate-cost", type=float, help="Penalty weight for changes in raw policy actions between control steps")
    parser.add_argument("--sustained-spin", action="store_true",
                        help="Favor sustained world yaw above 10 rad/s and allow head counterbalance")
    parser.add_argument("--orbit", action="store_true",
                        help="Allow leaning around a pivot and phase in braking over 1.25 seconds")
    parser.add_argument("--refine-spin", action="store_true",
                        help="Reduce exploration noise and emphasize sustained speeds above 13 rad/s")
    parser.add_argument("--architecture", choices=("mlp", "history", "gru"),
                        help="Compare actors from the same MLP checkpoint with fresh Adam moments")
    parser.add_argument("--continue-history", action="store_true",
                        help="Fine-tune a trained ten-frame actor, retaining its optimizer and reducing exploration")
    parser.add_argument("--heading-bonus", action="store_true",
                        help="Reward filtered heading changes above 15.5 rad/s during history fine-tuning")
    parser.add_argument("--steady-center", action="store_true",
                        help="Reward long-term pivot stability during extended spin drills")
    args = parser.parse_args()
    if args.steady_center and not args.orbit:
        parser.error("--steady-center requires --orbit")
    if args.heading_bonus and not args.continue_history:
        parser.error("--heading-bonus requires --continue-history")
    if args.continue_history and (args.architecture != "history" or not args.refine_spin):
        parser.error("--continue-history requires --architecture history and --refine-spin")
    if args.refine_spin and not args.sustained_spin:
        parser.error("--refine-spin requires --sustained-spin")
    if args.orbit and not args.turn_drills:
        parser.error("--orbit requires --turn-drills")
    if not math.isfinite(args.yaw_rate) or args.yaw_rate <= 0:
        parser.error("--yaw-rate must be finite and positive")
    for option, value in (
        ("--foot-clearance-target", args.foot_clearance_target),
        ("--action-rate-cost", args.action_rate_cost),
    ):
        if value is not None and (not math.isfinite(value) or value < 0):
            parser.error(f"{option} must be finite and nonnegative")

    cfg = TrainConfig.from_task(TASK)
    cfg.env.scene.num_envs = args.envs
    cfg.env.episode_length_s = 24.0
    _collapse_curricula_to_final(cfg.env)
    cfg.env.curriculum.pop("standing_envs", None)
    cfg.env.curriculum.pop("action_rate_weight", None)

    twist = cfg.env.commands["twist"]
    twist.ranges.lin_vel_x = (0.0, 0.0)
    twist.ranges.lin_vel_y = (0.0, 0.0)
    twist.ranges.ang_vel_z = (-args.yaw_rate, args.yaw_rate)
    twist.rel_turn_in_place_envs = 0.0
    twist.rel_forward_envs = 0.0
    twist.rel_standing_envs = 0.25
    twist.resampling_time_range = (7.0, 9.0)

    rewards = cfg.env.rewards
    rewards.pop("angular_momentum", None)
    rewards["track_linear_velocity"].weight = 3.0
    rewards["track_angular_velocity"].weight = 4.0
    rewards["track_angular_velocity"].params["std"] = 1.0
    rewards["action_rate_l2"].weight = -0.25
    rewards["directed_yaw"] = RewardTermCfg(func=directed_yaw, weight=2.0)
    rewards["stop_residual"] = RewardTermCfg(func=stop_residual, weight=-1.0)

    if args.turn_drills:
        cfg.env.commands["twist"] = TurnDrillCommandCfg(
            **{field.name: getattr(twist, field.name) for field in fields(twist) if field.init}
        )
        rewards["track_linear_velocity"].weight = 4.0
        rewards["stop_residual"].weight = -1.5
        rewards["excessive_tilt"] = RewardTermCfg(func=excessive_tilt, weight=-8.0)

    if args.prioritize_turn_rate:
        rewards.pop("air_time", None)
        rewards["directed_yaw"].weight = 4.0
        rewards["action_rate_l2"].weight = -0.15

    if args.foot_clearance_target is not None:
        for name in ("foot_clearance", "foot_swing_height"):
            rewards[name].params["target_height"] = args.foot_clearance_target
    if args.action_rate_cost is not None:
        rewards["action_rate_l2"].weight = -args.action_rate_cost

    if args.sustained_spin:
        cfg.env.curriculum.pop("head_pose_bias_weight", None)
        rewards.pop("head_pose_bias", None)
        rewards["head_pose_tracking"].weight *= 0.25
        rewards["sustained_spin"] = RewardTermCfg(func=sustained_spin, weight=7.0)
        rewards["stop_residual"].func = braking_cost

    if args.orbit:
        rewards["track_linear_velocity"].weight = 1.0
        rewards["orbit_center"] = RewardTermCfg(func=orbit_center, weight=5.0)
        rewards["upright"].weight = 0.5
        rewards["body_ang_vel"].weight *= 0.2
        rewards["excessive_tilt"].params["turn_degrees"] = 32.0
        rewards["stop_residual"].func = coast_to_stop

    if args.steady_center:
        cfg.env.commands["twist"].long_turns = True
        rewards["orbit_center"] = RewardTermCfg(func=steady_center, weight=32.0)
        rewards["track_linear_velocity"].weight = 0.0

    if args.refine_spin:
        rewards["sustained_spin"].params["threshold"] = 14.5 if args.continue_history else 13.0
        rewards["sustained_spin"].weight = 16.0
        cfg.agent.algorithm.entropy_coef = 0.001

    if args.heading_bonus:
        rewards["sustained_spin"].params.update(threshold=15.5, track_heading=True)
        rewards["sustained_spin"].weight = 24.0

    if args.architecture:
        from turn_models import configure_actor
        configure_actor(cfg.env, cfg.agent, args.architecture)
        cfg.agent.algorithm.learning_rate = 0.00005

    cfg.agent.logger = "tensorboard"
    cfg.agent.run_name = args.name
    cfg.agent.max_iterations = args.iterations
    cfg.agent.save_interval = 50
    os.environ["MICRODUCK_WARM_START"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        checkpoint = args.checkpoint.resolve(strict=True)
        if args.refine_spin or args.architecture:
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if args.continue_history:
                actor = state["actor_state_dict"]
                if actor["mlp.0.weight"].shape[1] != 650:
                    parser.error("--continue-history requires a 650-input history checkpoint")
                actor["distribution.std_param"].mul_(0.7)
            elif args.architecture:
                from turn_models import expand_actor
                expand_actor(state, args.architecture, cfg.agent.algorithm.learning_rate)
            else:
                state["actor_state_dict"]["distribution.std_param"].mul_(0.45)
            checkpoint = Path(tmp) / "refine.pt"
            torch.save(state, checkpoint)
        consume_init_flag(["--init-checkpoint", str(checkpoint)])
        install_init_checkpoint_patch()
        launch_training(TASK, cfg)


if __name__ == "__main__":
    main()
