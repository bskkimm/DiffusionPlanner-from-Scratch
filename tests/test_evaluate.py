import json

import numpy as np
import torch
from test_model import config

from diffusion_planner import DiffusionPlanner
from diffusion_planner.data import NuPlanDataset
from diffusion_planner.evaluate import open_loop_metrics


def _write_sample(path):
    cfg = config()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        ego_current_state=np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        neighbor_agents_past=np.zeros((cfg.agent_num, cfg.time_len, 11), dtype=np.float32),
        static_objects=np.zeros((cfg.static_objects_num, 10), dtype=np.float32),
        lanes=np.zeros((cfg.lane_num, cfg.lane_len, cfg.lane_state_dim), dtype=np.float32),
        lanes_speed_limit=np.zeros((cfg.lane_num, 1), dtype=np.float32),
        lanes_has_speed_limit=np.zeros((cfg.lane_num, 1), dtype=bool),
        route_lanes=np.zeros((cfg.route_num, cfg.lane_len, cfg.route_state_dim), dtype=np.float32),
        ego_agent_future=np.zeros((cfg.future_len, 3), dtype=np.float32),
        neighbor_agents_future=np.zeros(
            (cfg.predicted_neighbor_num, cfg.future_len, 3), dtype=np.float32
        ),
    )
    return cfg


def test_open_loop_metrics_are_deterministic_and_preserve_training_state(tmp_path):
    source = "a" * 64
    relative = f"dev/shards/{source}/sg-one-north_0123456789abcdef.npz"
    cfg = _write_sample(tmp_path / relative)
    manifest = tmp_path / "monitor.json"
    manifest.write_text(json.dumps([relative]))
    dataset = NuPlanDataset(
        tmp_path,
        manifest,
        past_neighbors=cfg.agent_num,
        predicted_neighbors=cfg.predicted_neighbor_num,
    )
    torch.manual_seed(8)
    model = DiffusionPlanner(cfg).train()
    rng_before = torch.get_rng_state().clone()

    first = open_loop_metrics(
        model,
        dataset,
        device=torch.device("cpu"),
        batch_size=1,
        seeds=[17, 42],
        steps=2,
    )
    second = open_loop_metrics(
        model,
        dataset,
        device=torch.device("cpu"),
        batch_size=1,
        seeds=[17, 42],
        steps=2,
    )

    assert first == second
    assert model.training
    torch.testing.assert_close(torch.get_rng_state(), rng_before, rtol=0, atol=0)
    assert first["17"]["all"]["count"] == 1
    assert first["17"]["city:sg-one-north/endpoint:near_start"]["count"] == 1
    assert first["17"][f"source:{source}/endpoint:near_start"]["count"] == 1
