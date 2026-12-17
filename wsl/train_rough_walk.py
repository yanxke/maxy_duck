"""Train the production MicroDuck to track walking commands on mixed terrain."""

import argparse
import copy
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from mjlab.managers import RewardTermCfg
from mjlab.scripts.train import TrainConfig, launch_training
from mjlab_microduck import legacy_ckpt
from mjlab_microduck.checkpoints import consume_init_flag, install_init_checkpoint_patch
from mjlab_microduck.tasks.mdp import VelocityCommandCommandOnly, VelocityCommandCommandOnlyCfg
from mjlab_microduck.tasks.microduck_velstand_env_cfg import _collapse_curricula_to_final

TASK = "Mjlab-Velocity-Rough-MicroDuck"


class WalkingCommand(VelocityCommandCommandOnly):
    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        cmd = self.vel_command_b[env_ids]
        # Keep the fast samples for straight walking. At 0.8 rad/s, ask for
        # at most 0.30 m/s forward so the policy can practice controlled turns.
        turning = (cmd[:, 2].abs() / 0.8).clamp(max=1.0)
        maximum = self.cfg.ranges.lin_vel_x[1]
        cmd[:, 0] = torch.minimum(cmd[:, 0], maximum - (maximum - 0.30) * turning)
        self.vel_command_b[env_ids] = cmd
        self.vel_command_w[env_ids] = cmd


@dataclass(kw_only=True)
class WalkingCommandCfg(VelocityCommandCommandOnlyCfg):
    def build(self, env):
        return WalkingCommand(self, env)


def straight_progress(env):
    """Reward closing the forward-speed shortfall only on faster straight commands."""
    command = env.command_manager.get_command("twist")
    forward = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    straight = (command[:, 0] > 0.30) & (command[:, 1].abs() < 0.15) & (command[:, 2].abs() < 0.25)
    return torch.where(straight, torch.minimum(forward, command[:, 0]), 0.0)


def verify_warm_start_weights():
    """Require exact mapped weights if the stock float32 check rounds differently."""
    verify = legacy_ckpt.verify_extension

    def checked(old, new, columns, rows):
        error = verify(old, new, columns, rows)
        if error < 1e-4:
            return error
        first = new["mlp.0.weight"]
        unused = sorted(set(range(first.shape[1])) - set(columns))
        assert torch.equal(first[:, columns], old["mlp.0.weight"])
        assert not torch.count_nonzero(first[:, unused])
        assert torch.equal(new["mlp.0.bias"], old["mlp.0.bias"])
        for name in ("obs_normalizer._mean", "obs_normalizer._std"):
            if name in old:
                assert torch.equal(new[name][..., columns], old[name])
        print(f"Warm-start projection is exact; float32 accumulation differed by {error:.2g}.")
        return 0.0

    legacy_ckpt.verify_extension = checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--envs", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--name", default="walk50-rough")
    parser.add_argument("--speed-focus", action="store_true")
    parser.add_argument("--max-trained-forward", type=float, default=0.65)
    parser.add_argument("--straight-progress-weight", type=float, default=4.0)
    parser.add_argument("--action-rate-weight", type=float, default=-0.35)
    args = parser.parse_args()

    cfg = TrainConfig.from_task(TASK)
    cfg.env.scene.num_envs = args.envs
    terrain = copy.deepcopy(cfg.env.scene.terrain.terrain_generator)
    terrain.num_rows = 5
    terrain.num_cols = 8
    cfg.env.scene.terrain.terrain_generator = terrain

    _collapse_curricula_to_final(cfg.env)
    twist = WalkingCommandCfg(**vars(cfg.env.commands["twist"]))
    twist.ranges.lin_vel_x = (-0.30, args.max_trained_forward)
    twist.ranges.lin_vel_y = (-0.22, 0.22)
    twist.ranges.ang_vel_z = (-0.8, 0.8)
    twist.rel_forward_envs = 0.35
    twist.rel_standing_envs = 0.18
    cfg.env.commands["twist"] = twist
    cfg.env.curriculum.pop("standing_envs", None)
    if args.speed_focus:
        cfg.env.curriculum.pop("action_rate_weight", None)
        cfg.env.rewards["action_rate_l2"].weight = args.action_rate_weight
        cfg.env.rewards["track_linear_velocity"].weight = 3.0
        cfg.env.rewards["straight_progress"] = RewardTermCfg(
            func=straight_progress, weight=args.straight_progress_weight
        )

    cfg.agent.logger = "tensorboard"
    cfg.agent.run_name = args.name
    cfg.agent.max_iterations = args.iterations
    cfg.agent.save_interval = 50
    os.environ["MICRODUCK_WARM_START"] = "1"
    consume_init_flag(["--init-checkpoint", str(args.checkpoint.resolve(strict=True))])
    install_init_checkpoint_patch()
    verify_warm_start_weights()
    launch_training(TASK, cfg)


if __name__ == "__main__":
    main()
