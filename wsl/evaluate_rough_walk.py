"""Measure straight walking, moving turns and stops on held-out simulation starts."""

import argparse
import copy
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

import mjlab_microduck.tasks  # noqa: F401
from mjlab_microduck.layout import legacy_action_index, legacy_obs_index


def onnx_actor(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs()[0], session.get_outputs()[0]
    if inputs.shape[-1] != 61 or outputs.shape[-1] != 14:
        raise ValueError("Expected a 61-input, 14-action legacy ONNX policy")
    observation_indices = legacy_obs_index()
    action_indices = legacy_action_index()

    def act(obs):
        values = obs["actor"][:, observation_indices].contiguous().cpu().numpy()
        legacy = np.concatenate([
            session.run([outputs.name], {inputs.name: row[None, :]})[0] for row in values
        ])
        actions = torch.zeros((len(values), 15), dtype=torch.float32, device=obs["actor"].device)
        actions[:, action_indices] = torch.from_numpy(legacy).to(actions.device)
        return actions

    return act


def measure(checkpoint, rough, worlds, seed, forward_command):
    task = f"Mjlab-Velocity-{'Rough' if rough else 'Flat'}-MicroDuck"
    cfg = load_env_cfg(task, play=True)
    cfg.seed = seed
    cfg.scene.num_envs = worlds
    cfg.terminations.clear()
    cfg.events.pop("push_robot", None)
    if rough:
        terrain = copy.deepcopy(cfg.scene.terrain.terrain_generator)
        terrain.num_rows = 4
        terrain.num_cols = 6
        terrain.sub_terrains.pop("flat", None)
        cfg.scene.terrain.terrain_generator = terrain
    twist_cfg = cfg.commands["twist"]
    twist_cfg.resampling_time_range = (60.0, 60.0)
    twist_cfg.rel_standing_envs = 0.0
    twist_cfg.rel_turn_in_place_envs = 0.0
    twist_cfg.rel_forward_envs = 0.0
    twist_cfg.rel_heading_envs = 0.0

    train_cfg = load_rl_cfg(task)
    raw = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw, clip_actions=train_cfg.clip_actions)
    try:
        runner = load_runner_cls(task)(env, asdict(train_cfg), device="cuda:0")
        if checkpoint.suffix.lower() == ".onnx":
            actor = onnx_actor(checkpoint)
        else:
            runner.load(str(checkpoint), map_location="cuda:0")
            actor = runner.get_inference_policy(device="cuda:0")
        obs = env.get_observations()
        robot = raw.scene["robot"]
        origin = robot.data.root_link_pos_w[:, :2].clone()
        twist = raw.command_manager.get_command("twist")
        sign = torch.where(torch.arange(worlds, device=raw.device) % 2 == 0, 1.0, -1.0)
        alive = torch.ones(worlds, dtype=torch.bool, device=raw.device)
        sums = torch.zeros((3, worlds), device=raw.device)
        counts = torch.zeros_like(sums)
        turn_forward_sum = torch.zeros(worlds, device=raw.device)
        farthest = torch.zeros(worlds, device=raw.device)
        command_slice = slice(51, 54)  # 6 IMU + three blocks of 15 servo values.
        assert obs["actor"].shape[-1] == 65
        phases = [(6.0, forward_command, 0.0), (4.0, 0.20, 0.60), (4.0, 0.0, 0.0)]
        with torch.inference_mode():
            for phase, (duration, forward, yaw) in enumerate(phases):
                twist[:, 0] = forward
                twist[:, 1] = 0.0
                twist[:, 2] = yaw * sign
                for step in range(round(duration / raw.step_dt)):
                    obs["actor"][:, command_slice] = twist
                    obs, _, _, _ = env.step(actor(obs))
                    gravity = robot.data.projected_gravity_b
                    vel = robot.data.root_link_lin_vel_b
                    alive &= torch.isfinite(vel).all(dim=1) & (-gravity[:, 2] >= 0.5)
                    position = robot.data.root_link_pos_w[:, :2]
                    farthest = torch.where(alive, torch.maximum(farthest, (position - origin).abs().amax(dim=1)), farthest)
                    if step * raw.step_dt >= 2.0:
                        value = (vel[:, 0] if phase == 0 else
                                 robot.data.root_link_ang_vel_b[:, 2] * sign if phase == 1
                                 else torch.linalg.vector_norm(vel[:, :2], dim=1))
                        sums[phase] += torch.where(alive, value, 0.0)
                        counts[phase] += alive
                        if phase == 1:
                            turn_forward_sum += torch.where(alive, vel[:, 0], 0.0)

        def per_world_mean(total, phase):
            has_samples = counts[phase] > 0
            if not has_samples.any():
                return None
            return float((total[has_samples] / counts[phase, has_samples]).mean())

        return {
            "terrain": "mixed non-flat tiles" if rough else "flat",
            "worlds": worlds,
            "survived_all_phases": int(alive.sum()),
            "forward_command_mps": forward_command,
            "forward_speed_mps": per_world_mean(sums[0], 0),
            "forward_speed_during_turn_mps": per_world_mean(turn_forward_sum, 1),
            "signed_yaw_rate_at_0.60_radps": per_world_mean(sums[1], 1),
            "planar_speed_after_stop_mps": per_world_mean(sums[2], 2),
            "worlds_travelled_over_1.3m_from_start": int((farthest > 1.3).sum()),
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--worlds", type=int, default=48)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--forward-command", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = [
        measure(args.checkpoint, rough, args.worlds, args.seed, args.forward_command)
        for rough in (False, True)
    ]
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
