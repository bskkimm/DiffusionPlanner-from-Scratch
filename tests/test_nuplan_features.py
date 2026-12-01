"""Synthetic SDK-shaped fixtures, not evidence of simulator preprocessing parity."""

import math
from types import SimpleNamespace as NS

import pytest
import torch
from test_model import config

from diffusion_planner.nuplan_features import AgentFeatureProvider


def obj(token, kind, x, y, *, heading=0, vx=0, vy=0):
    return NS(
        track_token=token,
        tracked_object_type=NS(name=kind),
        center=NS(x=x, y=y, heading=heading),
        box=NS(width=2, length=4),
        velocity=NS(x=vx, y=vy),
    )


class TrackedObjects:
    """Match the SDK's iterable TrackedObjects container, not a bare list."""

    def __init__(self, objects):
        self.tracked_objects = objects

    def __iter__(self):
        return iter(self.tracked_objects)


def scene(frames, *, interval=0.1):
    history = NS(
        observation_buffer=[NS(tracked_objects=TrackedObjects(frame)) for frame in frames],
        current_state=(
            NS(
                rear_axle=NS(x=10, y=20, heading=math.pi / 2),
                dynamic_car_state=NS(
                    rear_axle_velocity_2d=NS(x=4.0, y=-1.0),
                    rear_axle_acceleration_2d=NS(x=2.0, y=0.5),
                    angular_velocity=0.3,
                ),
                tire_steering_angle=0.2,
            ),
            None,
        ),
        sample_interval=interval,
    )
    return NS(history=history)


def test_frame_rotation_identity_and_missing_history():
    cfg = config()
    frames = [
        [obj("b", "VEHICLE", 12, 20), obj("a", "PEDESTRIAN", 10, 24)],
        [obj("a", "PEDESTRIAN", 10, 23)],
        [],
        [
            obj("a", "PEDESTRIAN", 10, 22, heading=math.pi / 2, vx=0, vy=3),
            obj("b", "VEHICLE", 11, 20),
        ],
    ]
    result = AgentFeatureProvider(cfg)(scene(frames), None)
    agents = result["neighbor_agents_past"][0]
    assert agents.shape == (cfg.agent_num, cfg.time_len, 11)
    torch.testing.assert_close(
        agents[0, -1, :8],
        torch.tensor([0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 2.0, 4.0]),
        atol=1e-6,
        rtol=0,
    )
    torch.testing.assert_close(
        agents[1, -1, :8], torch.tensor([2.0, 0.0, 1.0, 0.0, 3.0, 0.0, 2.0, 4.0]), atol=1e-6, rtol=0
    )
    assert agents[0, -1, 8:].tolist() == [1, 0, 0]
    assert agents[1, -1, 8:].tolist() == [0, 1, 0]
    # Missing intermediate observation is filled from the next observation.
    torch.testing.assert_close(agents[1, 2], agents[1, 3])
    assert agents[2].count_nonzero() == 0


def test_static_objects_and_no_agents():
    cfg = config()
    frames = [[], [], [], [obj("s", "TRAFFIC_CONE", 10, 22)]]
    result = AgentFeatureProvider(cfg)(scene(frames), None)
    assert result["neighbor_agents_past"].count_nonzero() == 0
    static = result["static_objects"][0, 0]
    torch.testing.assert_close(static[:2], torch.tensor([2.0, 0.0]), atol=1e-6, rtol=0)
    torch.testing.assert_close(static[4:6], torch.tensor([2.0, 4.0]))
    assert static[6:].tolist() == [0, 0, 1, 0]


def test_missing_history_and_sampling_rate_fail():
    provider = AgentFeatureProvider(config())
    with pytest.raises(ValueError, match="history"):
        provider(scene([[]]), None)
    with pytest.raises(ValueError, match="0.1"):
        provider(scene([[], [], [], []], interval=0.5), None)


def test_map_provider_composition_and_track_identity_validation():
    cfg = config()
    extra = {
        name: torch.zeros(1)
        for name in ("lanes", "lanes_speed_limit", "lanes_has_speed_limit", "route_lanes")
    }
    current = scene([[], [], [], []])
    init = object()
    provider = AgentFeatureProvider(cfg, lambda current_input, initialization: extra)
    assert all(provider(current, init)[name] is tensor for name, tensor in extra.items())
    broken = AgentFeatureProvider(cfg, lambda *_: {})
    with pytest.raises(ValueError, match="map provider"):
        broken(current, init)
    duplicate = obj("same", "VEHICLE", 10, 21)
    with pytest.raises(ValueError, match="duplicate"):
        AgentFeatureProvider(cfg)(scene([[], [], [], [duplicate, duplicate]]), None)


def test_ego_dynamics_use_sdk_rear_axle_local_values():
    result = AgentFeatureProvider(config())(scene([[], [], [], []]), None)
    torch.testing.assert_close(
        result["ego_current_state"],
        torch.tensor([[0.0, 0.0, 1.0, 0.0, 4.0, -1.0, 2.0, 0.5, 0.2, 0.3]]),
    )
