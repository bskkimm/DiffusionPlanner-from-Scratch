"""Synthetic actual-SDK integration; no nuPlan data or map database is used."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("nuplan")

from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.maps.maps_datatypes import (
    SemanticMapLayer,
    TrafficLightStatusData,
    TrafficLightStatusType,
)
from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import (
    SimulationIteration,
)
from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
from test_model import config

from diffusion_planner import DiffusionPlanner
from diffusion_planner.nuplan_adapter import NuPlanPlanner, validate_features
from diffusion_planner.nuplan_features import AgentFeatureProvider
from diffusion_planner.nuplan_map import MapProvider


def test_sdk_objects_through_feature_providers_and_planner():
    cfg = config()
    ego_states = [
        EgoState.build_from_rear_axle(
            rear_axle_pose=StateSE2(float(i) * 0.1, 0.0, 0.0),
            rear_axle_velocity_2d=StateVector2D(1.0, 0.0),
            rear_axle_acceleration_2d=StateVector2D(0.0, 0.0),
            tire_steering_angle=0.0,
            time_point=TimePoint(i * 100_000),
            vehicle_parameters=get_pacifica_parameters(),
        )
        for i in range(cfg.time_len)
    ]
    vehicle = Agent(
        TrackedObjectType.VEHICLE,
        OrientedBox(StateSE2(5.0, 1.0, 0.0), 4.0, 2.0, 1.5),
        StateVector2D(1.0, 0.0),
        SceneObjectMetadata(0, "vehicle", 1, "track-1"),
    )
    cone = StaticObject(
        TrackedObjectType.TRAFFIC_CONE,
        OrientedBox(StateSE2(3.0, 2.0, 0.0), 0.5, 0.5, 1.0),
        SceneObjectMetadata(0, "cone", 2, "track-2"),
    )
    observations = [DetectionsTracks(TrackedObjects([vehicle, cone])) for _ in ego_states]
    history = SimulationHistoryBuffer(deque(ego_states), deque(observations), sample_interval=0.1)

    def path(y):
        return SimpleNamespace(discrete_path=[StateSE2(0, y, 0), StateSE2(10, y, 0)])

    lane = SimpleNamespace(
        id="7",
        baseline_path=path(0),
        left_boundary=path(1),
        right_boundary=path(-1),
        speed_limit_mps=10.0,
        get_roadblock_id=lambda: "roadblock",
    )

    class Map:
        def get_proximal_map_objects(self, point, radius, layers):
            assert radius == 100.0
            return {
                layer: [lane] if layer == SemanticMapLayer.LANE_CONNECTOR else []
                for layer in layers
            }

    initialization = PlannerInitialization(["roadblock"], StateSE2(10, 0, 0), Map())
    planner_input = PlannerInput(
        SimulationIteration(ego_states[-1].time_point, len(ego_states) - 1),
        history,
        [TrafficLightStatusData(TrafficLightStatusType.RED, 7, ego_states[-1].time_us)],
    )
    provider = AgentFeatureProvider(cfg, MapProvider(cfg))
    features = provider(planner_input, initialization)
    validate_features(features, cfg)
    assert features["neighbor_agents_past"][0, 0, -1, 8] == 1
    assert features["static_objects"][0, 0, 8] == 1
    assert features["lanes"][0, 0, 0, 10] == 1
    assert features["route_lanes"].count_nonzero() > 0
    torch.set_num_threads(1)
    planner = NuPlanPlanner(model=DiffusionPlanner(cfg), feature_provider=provider, steps=2)
    planner.initialize(initialization)
    trajectory = planner.compute_planner_trajectory(planner_input)
    assert isinstance(trajectory, InterpolatedTrajectory)
    states = trajectory.get_sampled_trajectory()
    assert len(states) == cfg.future_len + 1
    assert all(isinstance(state, EgoState) for state in states)
    assert states[0].time_point == ego_states[-1].time_point
