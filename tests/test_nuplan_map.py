"""Synthetic map contracts; not an official SDK or closed-loop parity test."""

from types import SimpleNamespace as NS

import pytest
import torch
from test_model import config

from diffusion_planner.nuplan_map import MapProvider


def line(coords):
    return NS(discrete_path=[NS(x=x, y=y) for x, y in coords])


def lane(identifier, x, roadblock, *, speed=5):
    return NS(
        id=identifier,
        get_roadblock_id=lambda: roadblock,
        speed_limit_mps=speed,
        baseline_path=line([(x, 0), (x + 3, 0)]),
        left_boundary=line([(x + 3, 1), (x, 1)]),
        right_boundary=line([(x, -1), (x + 3, -1)]),
    )


def setup(lanes, route=("r",), lights=()):
    class Map:
        def get_proximal_map_objects(self, point, radius, layers):
            return {layers[0]: lanes, layers[1]: []}

    current = NS(
        history=NS(current_state=(NS(rear_axle=NS(x=0, y=0, heading=0)), None)),
        traffic_light_data=lights,
    )
    return current, NS(map_api=Map(), route_roadblock_ids=route)


def test_lanes_geometry_lights_speed_route_and_padding():
    cfg = config()
    near, far = lane("2", 0, "r"), lane("8", 10, "other", speed=None)
    current, init = setup([far, near], lights=[NS(lane_connector_id="2", status=NS(name="RED"))])
    result = MapProvider(cfg, layers=("lane", "connector"), point_factory=lambda x, y: (x, y))(
        current, init
    )
    assert result["lanes"].shape == (1, cfg.lane_num, cfg.lane_len, 12)
    assert result["route_lanes"].shape == (1, cfg.route_num, cfg.lane_len, 12)
    features = result["lanes"][0, 0]
    torch.testing.assert_close(
        features[:, :2], torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    )
    torch.testing.assert_close(
        features[:, 2:4], torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    )
    torch.testing.assert_close(features[:, 4:8], torch.tensor([[0.0, 1.0, 0.0, -1.0]]).expand(4, 4))
    assert features[:, 8:].tolist() == [[0, 0, 1, 0]] * 4
    assert result["lanes_has_speed_limit"][0, :, 0].tolist() == [True, False, False]
    assert result["lanes_speed_limit"][0, :, 0].tolist() == [5, 0, 0]
    torch.testing.assert_close(result["route_lanes"][0, 0], features)
    assert result["route_lanes"][0, 1].count_nonzero() == 0


def test_missing_or_degenerate_geometry_fails():
    bad = lane("2", 0, "r")
    bad.left_boundary = None
    current, init = setup([bad])
    provider = MapProvider(
        config(), layers=("lane", "connector"), point_factory=lambda x, y: (x, y)
    )
    with pytest.raises(ValueError, match="boundary"):
        provider(current, init)
    bad.left_boundary = line([(0, 1), (0, 1)])
    with pytest.raises(ValueError, match="geometry"):
        provider(current, init)


def test_rotated_frame_and_unknown_light():
    import math

    cfg = config()
    current, init = setup([lane("2", 0, "r")])
    current.history.current_state[0].rear_axle.heading = math.pi / 2
    provider = MapProvider(cfg, layers=("lane", "connector"), point_factory=lambda x, y: (x, y))
    features = provider(current, init)["lanes"][0, 0]
    torch.testing.assert_close(features[1, :2], torch.tensor([0.0, -1.0]), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        features[1, 4:8], torch.tensor([1.0, 0.0, -1.0, 0.0]), atol=1e-6, rtol=0
    )
    assert features[:, 8:].tolist() == [[0, 0, 0, 1]] * 4


def test_map_provider_composes_with_agent_provider():
    import math

    from test_nuplan_features import scene

    from diffusion_planner.nuplan_features import AgentFeatureProvider

    cfg = config()
    current, init = setup([lane("2", 0, "r")])
    sdk_history = scene([[], [], [], []]).history
    sdk_history.current_state[0].rear_axle.x = 0
    sdk_history.current_state[0].rear_axle.y = 0
    sdk_history.current_state[0].rear_axle.heading = 0
    current.history = sdk_history
    assert math.isclose(current.history.sample_interval, 0.1)
    map_provider = MapProvider(cfg, layers=("lane", "connector"), point_factory=lambda x, y: (x, y))
    result = AgentFeatureProvider(cfg, map_provider)(current, init)
    assert set(result) == {
        "ego_current_state",
        "neighbor_agents_past",
        "static_objects",
        "lanes",
        "lanes_speed_limit",
        "lanes_has_speed_limit",
        "route_lanes",
    }
    assert result["lanes"][0, 0].count_nonzero() > 0


def test_route_lanes_are_not_lost_when_scene_lane_capacity_is_full():
    cfg = config()
    cfg.lane_num = 1
    cfg.route_num = 2
    current, init = setup([lane("nonroute", 0, "other"), lane("route", 6, "r")])
    provider = MapProvider(cfg, layers=("lane", "connector"), point_factory=lambda x, y: (x, y))
    result = provider(current, init)
    assert result["lanes"][0, 0, 0, 0] == 0
    assert result["route_lanes"][0, 0, 0, 0] == 6
