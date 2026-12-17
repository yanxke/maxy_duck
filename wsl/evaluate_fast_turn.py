"""Measure rest, turn onset, five-second sustained yaw, and braking."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import mjlab_microduck.tasks  # noqa: F401

TASK = "Mjlab-Velocity-Flat-MicroDuck"


def median(values):
    return round(float(torch.quantile(values.float(), 0.5)), 4) if values.numel() else None


def measure(checkpoint, rate, worlds, seed, ramp_step_seconds=0.0, architecture="mlp"):
    cfg = load_env_cfg(TASK, play=True)
    cfg.seed = seed
    cfg.scene.num_envs = worlds
    cfg.terminations.clear()
    cfg.events.pop("push_robot", None)
    twist_cfg = cfg.commands["twist"]
    twist_cfg.resampling_time_range = (60.0, 60.0)
    for name in ("standing", "heading", "forward", "turn_in_place"):
        setattr(twist_cfg, f"rel_{name}_envs", 0.0)

    agent_cfg = load_rl_cfg(TASK)
    if architecture != "mlp":
        from turn_models import FRAMES, configure_actor
        configure_actor(cfg, agent_cfg, architecture)
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
    try:
        runner = load_runner_cls(TASK)(env, asdict(agent_cfg), device="cuda:0")
        runner.load(str(checkpoint), map_location="cuda:0")
        actor = runner.get_inference_policy(device="cuda:0")
        obs = env.get_observations()
        assert obs["actor"].shape[-1] == (65 * FRAMES if architecture == "history" else 65)
        twist = raw.command_manager.get_command("twist")
        if architecture == "history":
            command_history = twist.new_zeros((worlds, FRAMES, 3))
        data = raw.scene["robot"].data
        sign = torch.where(torch.arange(worlds, device=raw.device) % 2 == 0, 1.0, -1.0)
        alive = torch.ones(worlds, dtype=torch.bool, device=raw.device)
        max_displacement = torch.zeros(worlds, device=raw.device)
        states = []
        hz = round(1 / raw.step_dt)
        rest_steps = 2 * hz
        ramp_step_ticks = round(ramp_step_seconds * hz)
        ramp_phases = [(ramp_step_ticks, float(yaw)) for yaw in range(1, math.ceil(rate))] if ramp_step_ticks else []
        brake_start = rest_steps + len(ramp_phases) * ramp_step_ticks + 7 * hz
        origin = None

        with torch.inference_mode():
            headings = []
            for steps, command in ((rest_steps, 0.0), *ramp_phases, (7 * hz, rate), (4 * hz, 0.0)):
                twist.zero_()
                twist[:, 2] = sign * command
                if command and origin is None:
                    origin = data.root_link_pos_w[:, :2].clone()
                for _ in range(steps):
                    if architecture == "history":
                        command_history = command_history.roll(-1, dims=1)
                        command_history[:, -1] = twist
                        obs["actor"][:, 51 * FRAMES:54 * FRAMES] = command_history.flatten(1)
                    else:
                        obs["actor"][:, 51:54] = twist
                    obs, _, _, _ = env.step(actor(obs))
                    yaw = data.root_link_ang_vel_b[:, 2].clone()
                    # Track the direction of the trunk's forward axis in the ground plane.
                    w, x, y, z = data.root_link_quat_w.unbind(dim=1)
                    headings.append(torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square())))
                    planar = torch.linalg.vector_norm(data.root_link_lin_vel_b[:, :2], dim=1)
                    upright = -data.projected_gravity_b[:, 2]
                    alive &= (upright >= 0.5) & torch.isfinite(yaw) & torch.isfinite(planar)
                    states.append(torch.stack((yaw, planar, upright)))
                    if command:
                        displacement = torch.linalg.vector_norm(data.root_link_pos_w[:, :2] - origin, dim=1)
                        max_displacement = torch.maximum(max_displacement, displacement)

        yaw, planar, upright = torch.stack(states, dim=1)
        tilt = upright[brake_start - 5 * hz:brake_start].clamp(-1, 1).acos().rad2deg().mean(dim=0)
        directed = yaw[rest_steps:brake_start] * sign
        held = directed[-5 * hz:]
        held_rate = held.mean(dim=0)
        delta = torch.stack(headings[brake_start - 5 * hz - 1:brake_start]).diff(dim=0)
        turns = torch.atan2(delta.sin(), delta.cos()) * sign
        heading_rate = turns.sum(dim=0) / 5
        slowest_heading = turns.unfold(0, hz, 1).sum(dim=-1).amin(dim=0)
        min_held_rate = held.unfold(0, hz, 1).mean(dim=-1).amin(dim=0)
        at_rest = (yaw[hz:rest_steps].abs().mean(dim=0) < 0.15) & (planar[hz:rest_steps].mean(dim=0) < 0.05)

        # Measure ramp-up and settling with a short window to ignore gait oscillations.
        window = max(1, round(0.25 * hz))
        ramp = directed.unfold(0, window, 1).mean(dim=-1) >= 0.8 * held_rate
        brake_yaw = yaw[brake_start:].abs().unfold(0, window, 1).mean(dim=-1)
        brake_planar = planar[brake_start:].unfold(0, window, 1).mean(dim=-1)
        settled = (brake_yaw < 0.15) & (brake_planar < 0.05)
        # Require the brake window and every subsequent window to stay below threshold.
        settled = settled.flip(0).cumprod(dim=0).flip(0).bool()
        stopped = settled[:3 * hz - window + 1].any(dim=0)
        complete = alive & at_rest & stopped & (min_held_rate > 0)

        def first_window(mask, select):
            has_event = select & mask.any(dim=0)
            return median((mask[:, has_event].int().argmax(dim=0) + window) / hz)

        result = {"target_yaw_rad_s": rate, "ramp_step_seconds": ramp_step_ticks / hz, "seed": seed, "worlds": worlds}
        result["architecture"] = architecture
        for name, select in (("left", sign > 0), ("right", sign < 0)):
            valid = select & complete
            result[name] = {
                "trials": int(select.sum()),
                "started_at_rest": int((select & at_rest).sum()),
                "upright_throughout": int((select & alive).sum()),
                "settled_within_three_seconds": int((select & alive & stopped).sum()),
                "stable_start_hold_stop": int(valid.sum()),
                "held_80_percent_of_target_in_every_second": int((valid & (min_held_rate >= 0.8 * rate)).sum()),
                "median_five_second_mean_yaw_rad_s": median(held_rate[valid]),
                "median_five_second_heading_rate_rad_s": median(heading_rate[valid]),
                "fastest_five_second_heading_rate_rad_s": float(heading_rate[valid].max()) if valid.any() else None,
                "median_slowest_second_heading_rad_s": median(slowest_heading[valid]),
                "completed_at_15_rad_s_or_faster": int((valid & (heading_rate >= 15)).sum()),
                "held_15_rad_s_in_every_second": int((valid & (slowest_heading >= 15)).sum()),
                "completed_at_17_rad_s_or_faster": int((valid & (heading_rate >= 17)).sum()),
                "held_17_rad_s_in_every_second": int((valid & (slowest_heading >= 17)).sum()),
                "completed_at_18_rad_s_or_faster": int((valid & (heading_rate >= 18)).sum()),
                "median_hold_tilt_degrees": median(tilt[valid]),
                "completed_at_13_rad_s_or_faster": int((valid & (heading_rate >= 13)).sum()),
                "median_slowest_second_yaw_rad_s": median(min_held_rate[valid]),
                "median_seconds_to_80_percent_of_hold_rate": first_window(ramp, valid),
                "median_seconds_to_settle": first_window(settled, valid),
                "median_max_turn_displacement_m": median(max_displacement[valid]),
            }
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--yaw-rate", type=float, required=True)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--ramp-step-seconds", type=float, default=0.0, help="Time between 1 rad/s steps to the target")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", choices=("mlp", "history", "gru"), default="mlp")
    args = parser.parse_args()
    if not math.isfinite(args.yaw_rate) or args.yaw_rate <= 0:
        parser.error("--yaw-rate must be finite and positive")
    if args.worlds < 2 or args.worlds % 2:
        parser.error("--worlds must be a positive even number")
    if not math.isfinite(args.ramp_step_seconds) or args.ramp_step_seconds < 0:
        parser.error("--ramp-step-seconds must be finite and nonnegative")
    result = measure(args.checkpoint, args.yaw_rate, args.worlds, args.seed, args.ramp_step_seconds, args.architecture)
    output = json.dumps(result, indent=2)
    args.output.write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
