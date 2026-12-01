"""Contract tests use fake SDK modules; they do not validate nuPlan preprocessing."""

import importlib
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_model import config, inputs


@pytest.fixture
def adapter(monkeypatch):
    modules = {
        "nuplan.planning.simulation.planner.abstract_planner": {
            "AbstractPlanner": type("AbstractPlanner", (), {})
        },
        "nuplan.planning.simulation.observation.observation_type": {
            "DetectionsTracks": type("DetectionsTracks", (), {})
        },
        "nuplan.planning.simulation.trajectory.interpolated_trajectory": {
            "InterpolatedTrajectory": lambda trajectory: trajectory
        },
        "nuplan.planning.simulation.planner.ml_planner.transform_utils": {
            "transform_predictions_to_states": lambda poses, history, horizon, interval: (
                poses,
                history,
                horizon,
                interval,
            )
        },
    }
    for name, attributes in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules.pop("diffusion_planner.nuplan_adapter", None)
    module = importlib.import_module("diffusion_planner.nuplan_adapter")
    yield module
    sys.modules.pop("diffusion_planner.nuplan_adapter", None)


def test_requires_a_feature_provider(adapter):
    with pytest.raises(ValueError, match="feature provider"):
        adapter.NuPlanPlanner(model=SimpleNamespace(), feature_provider=None)


def test_inference_converts_ego_future_to_sdk_trajectory(adapter, monkeypatch):
    cfg = config()
    batch = inputs(cfg, batch=1)
    batch["ego_current_state"] = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    calls = []

    def provider(current_input, initialization):
        calls.append((current_input, initialization))
        return batch

    class Model:
        config = cfg
        normalizer = SimpleNamespace(inverse=lambda x: x)

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, features):
            assert features["ego_current_state"][0, 0].item() == -0.5
            return {}, {"current_states": torch.zeros(1, cfg.participant_num, 4)}

    def sample(model, encoded, features, current, noise, *, steps):
        trajectory = torch.zeros_like(noise)
        trajectory[:, 0, 1:, 0] = 2
        trajectory[:, 0, 1:, 3] = 1
        return trajectory

    monkeypatch.setattr(adapter, "sample_dpm_solver", sample)
    planner = adapter.NuPlanPlanner(model=Model(), feature_provider=provider, steps=2)
    init = SimpleNamespace(map_api=object(), route_roadblock_ids=["route"])
    planner.initialize(init)
    current = SimpleNamespace(history=SimpleNamespace(ego_states=[object()]))
    poses, history, horizon, interval = planner.compute_planner_trajectory(current)
    assert calls == [(current, init)]
    np.testing.assert_allclose(poses[:, 0], 2)
    np.testing.assert_allclose(poses[:, 2], np.pi / 2)
    assert history is current.history.ego_states
    assert horizon == pytest.approx(cfg.future_len * 0.1) and interval == 0.1


def test_rejects_bad_shapes_and_nonfinite_values(adapter):
    cfg = config()
    batch = inputs(cfg, batch=1)
    batch["lanes"] = batch["lanes"][:, :-1]
    with pytest.raises(ValueError, match="lanes"):
        adapter.validate_features(batch, cfg)
    batch = inputs(cfg, batch=1)
    batch["route_lanes"][0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="route_lanes"):
        adapter.validate_features(batch, cfg)


def test_real_model_runs_with_synthetic_feature_provider(adapter):
    from diffusion_planner import DiffusionPlanner

    cfg = config()
    batch = inputs(cfg, batch=1)
    batch["ego_current_state"] = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    planner = adapter.NuPlanPlanner(
        model=DiffusionPlanner(cfg), feature_provider=lambda current, init: batch, steps=2
    )
    planner.initialize(object())
    poses, _, _, _ = planner.compute_planner_trajectory(
        SimpleNamespace(history=SimpleNamespace(ego_states=[object()]))
    )
    assert poses.shape == (cfg.future_len, 3)
    assert np.isfinite(poses).all()
