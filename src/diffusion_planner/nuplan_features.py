"""Independent SDK-shaped history extraction; official preprocessing parity is unverified.

The separate map provider must supply the remaining raw, batched map features.
History must have at least ``time_len`` samples at 10 Hz. Tracks are selected
from the current frame; missing earlier states are filled from the next known
state. Frame coordinates use the current ego rear axle, in meters and radians.
Ego motion comes directly from SDK local rear-axle dynamics and steering. This
differs from released inference, which zeros motion features, and from its
training preprocessing, which estimates steering and yaw rate from history.
"""

import math
from typing import Any, Protocol

import torch


class MapFeatureProvider(Protocol):
    """Return lanes, speed limits, availability and route_lanes tensors for B=1."""

    def __call__(self, current_input: Any, initialization: Any) -> dict[str, torch.Tensor]: ...


_DYNAMIC = {"VEHICLE": 0, "PEDESTRIAN": 1, "BICYCLE": 2}
_STATIC = {"CZONE_SIGN": 0, "BARRIER": 1, "TRAFFIC_CONE": 2, "GENERIC_OBJECT": 3}


class AgentFeatureProvider:
    """Extract agent/static features and optionally combine an independent map provider.

    Selection is distance-ordered and limits pedestrians/bicycles to 10 when
    capacity is exceeded. Equal-distance ties use track tokens for determinism;
    exact parity with upstream preprocessing has not been established.
    """

    def __init__(self, config, map_provider: MapFeatureProvider | None = None):
        self.config = config
        self.map_provider = map_provider

    def __call__(self, current_input, initialization):
        history = current_input.history
        if history.sample_interval is None or not math.isclose(
            history.sample_interval, 0.1, abs_tol=1e-6
        ):
            raise ValueError("history sampling interval must be 0.1 seconds")
        observations = list(history.observation_buffer)
        if len(observations) < self.config.time_len:
            raise ValueError("insufficient history for model time_len")
        observations = observations[-self.config.time_len :]
        frames = [list(obs.tracked_objects) for obs in observations]
        ego = history.current_state[0]
        anchor = ego.rear_axle
        cosine, sine = math.cos(anchor.heading), math.sin(anchor.heading)

        def pose(obj):
            dx, dy = obj.center.x - anchor.x, obj.center.y - anchor.y
            h = obj.center.heading - anchor.heading
            return [cosine * dx + sine * dy, -sine * dx + cosine * dy, math.cos(h), math.sin(h)]

        def distance(obj):
            return math.hypot(obj.center.x - anchor.x, obj.center.y - anchor.y)

        current = frames[-1]
        dynamic = [obj for obj in current if obj.tracked_object_type.name in _DYNAMIC]
        if any(not obj.track_token for obj in dynamic):
            raise ValueError("current dynamic objects must have track tokens")
        if len({obj.track_token for obj in dynamic}) != len(dynamic):
            raise ValueError("duplicate current track token")
        dynamic.sort(key=lambda obj: (distance(obj), obj.track_token))
        if len(dynamic) > self.config.agent_num:
            nonvehicles = [obj for obj in dynamic if obj.tracked_object_type.name != "VEHICLE"]
            vehicles = [obj for obj in dynamic if obj.tracked_object_type.name == "VEHICLE"]
            selected = nonvehicles[:10] + vehicles
            selected += nonvehicles[10 : 10 + max(0, self.config.agent_num - len(selected))]
            dynamic = sorted(selected, key=lambda obj: (distance(obj), obj.track_token))
        dynamic = dynamic[: self.config.agent_num]
        agents = torch.zeros(1, self.config.agent_num, self.config.time_len, 11)
        for index, present in enumerate(dynamic):
            latest = present
            for time in reversed(range(self.config.time_len)):
                matches = [obj for obj in frames[time] if obj.track_token == present.track_token]
                if len(matches) > 1:
                    raise ValueError("duplicate track token in history")
                if matches:
                    latest = matches[0]
                velocity = latest.velocity
                row = pose(latest) + [
                    cosine * velocity.x + sine * velocity.y,
                    -sine * velocity.x + cosine * velocity.y,
                    latest.box.width,
                    latest.box.length,
                ]
                agents[0, index, time, :8] = torch.tensor(row)
                agents[0, index, time, 8 + _DYNAMIC[present.tracked_object_type.name]] = 1
        static = torch.zeros(1, self.config.static_objects_num, 10)
        objects = [obj for obj in current if obj.tracked_object_type.name in _STATIC]
        objects.sort(key=lambda obj: (distance(obj), str(obj.track_token)))
        for index, obj in enumerate(objects[: self.config.static_objects_num]):
            static[0, index, :6] = torch.tensor(pose(obj) + [obj.box.width, obj.box.length])
            static[0, index, 6 + _STATIC[obj.tracked_object_type.name]] = 1
        dynamics = ego.dynamic_car_state
        velocity = dynamics.rear_axle_velocity_2d
        acceleration = dynamics.rear_axle_acceleration_2d
        result = {
            "ego_current_state": torch.tensor(
                [
                    [
                        0.0,
                        0,
                        1,
                        0,
                        velocity.x,
                        velocity.y,
                        acceleration.x,
                        acceleration.y,
                        ego.tire_steering_angle,
                        dynamics.angular_velocity,
                    ]
                ]
            ),
            "neighbor_agents_past": agents,
            "static_objects": static,
        }
        if self.map_provider is not None:
            map_features = self.map_provider(current_input, initialization)
            expected = {"lanes", "lanes_speed_limit", "lanes_has_speed_limit", "route_lanes"}
            if set(map_features) != expected:
                raise ValueError(f"map provider must supply exactly {sorted(expected)}")
            result.update(map_features)
        return result
