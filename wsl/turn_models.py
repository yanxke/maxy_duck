"""Temporal actor variants initialized to reproduce the 65-input turning MLP."""

import torch
from rsl_rl.models.rnn_model import RNNModel, _OnnxRNNModel
from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.utils import unpad_trajectories

TERMS = (3, 3, 15, 15, 15, 3, 4, 6, 1)
FRAMES = 10
HIDDEN = 256


def configure_actor(env, agent, architecture):
    if architecture == "history":
        env.observations["actor"].history_length = FRAMES
        # The production loader queries the 14-motor migration map even for
        # native checkpoints. Our stacked actor has no legacy equivalent.
        from mjlab_microduck import legacy_ckpt
        original = legacy_ckpt.group_legacy_index

        def history_index(names, dims):
            if dims == [size * FRAMES for size in TERMS]:
                return sum(dims), list(range(sum(dims)))
            return original(names, dims)

        legacy_ckpt.group_legacy_index = history_index
    elif architecture == "gru":
        agent.actor.class_name = "turn_models:TurnGRU"
        agent.actor.rnn_type = "gru"
        agent.actor.rnn_hidden_dim = HIDDEN


def expand_actor(state, architecture, learning_rate):
    actor = state["actor_state_dict"]
    weight = actor["mlp.0.weight"]
    assert weight.shape[1] == sum(TERMS)
    optimizer = state["optimizer_state_dict"]
    optimizer["state"].clear()
    group, = optimizer["param_groups"]
    group["lr"] = learning_rate
    if architecture == "history":
        # mjlab stores each term oldest-to-newest, then concatenates terms.
        for name in ("_mean", "_std", "_var"):
            key = "obs_normalizer." + name
            actor[key] = torch.cat([x.repeat(1, FRAMES) for x in actor[key].split(TERMS, -1)], -1)
        actor["mlp.0.weight"] = torch.cat([
            torch.nn.functional.pad(x, (x.size(1) * (FRAMES - 1), 0)) for x in weight.split(TERMS, -1)
        ], -1)
    elif architecture == "gru":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            gru = torch.nn.GRU(sum(TERMS), HIDDEN)
        actor.update({"rnn.rnn." + k: v for k, v in gru.state_dict().items()})
        actor["mlp.0.weight"] = torch.nn.functional.pad(weight, (0, HIDDEN))
        group["params"] = list(range(len(group["params"]) + len(gru.state_dict())))


class TurnGRU(RNNModel):
    """Keep the original observation path alongside the recurrent features."""

    def _get_latent_dim(self):
        return self.obs_dim + self.latent_dim

    def get_latent(self, obs, masks=None, hidden_state=None):
        x = MLPModel.get_latent(self, obs)
        memory = self.rnn(x, masks, hidden_state)
        if masks is None:
            memory = memory.squeeze(0)
        else:
            x = unpad_trajectories(x, masks)
        return torch.cat((x, memory), dim=-1)

    def as_onnx(self, verbose=False):
        return TurnGRUExport(self, verbose)


class TurnGRUExport(_OnnxRNNModel):
    def forward(self, obs, h_in):
        x = self.obs_normalizer(obs)
        memory, h_out = self.rnn(x.unsqueeze(0), h_in)
        out = self.mlp(torch.cat((x, memory.squeeze(0)), dim=-1))
        return self.deterministic_output(out), h_out
