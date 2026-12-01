"""Practical nuPlan-shaped map features; official preprocessing parity is unverified.

No route correction or route connectivity pruning is performed. Map objects must
expose lane center and both boundaries. All coordinates are measured in meters.
The optional SDK is imported only when default query types are required.
"""

import math

import numpy as np
import torch


def _resample(path, count, label):
    try:
        coords = np.asarray([(p.x, p.y) for p in path.discrete_path], dtype=np.float64)
    except (AttributeError, TypeError) as exc:
        raise ValueError(f"missing {label} geometry") from exc
    if coords.ndim != 2 or coords.shape[0] < 2 or coords.shape[1] != 2:
        raise ValueError(f"invalid {label} geometry")
    if not np.isfinite(coords).all():
        raise ValueError(f"nonfinite {label} geometry")
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distances) > 0]
    distances, coords = distances[keep], coords[keep]
    if len(distances) < 2:
        raise ValueError(f"degenerate {label} geometry")
    positions = np.linspace(0, distances[-1], count)
    return np.stack([np.interp(positions, distances, coords[:, axis]) for axis in (0, 1)], axis=1)


class MapProvider:
    """Build map tensors for AgentFeatureProvider; map lookup is injectable for tests."""

    def __init__(self, config, *, radius=100.0, layers=None, point_factory=None):
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive")
        if (layers is None) != (point_factory is None):
            raise ValueError("layers and point_factory must be supplied together")
        if config.lane_len < 2:
            raise ValueError("lane_len must be at least two")
        self.config, self.radius = config, radius
        self.layers, self.point_factory = layers, point_factory

    def __call__(self, current_input, initialization):
        if self.layers is None:
            try:
                from nuplan.common.actor_state.state_representation import Point2D
                from nuplan.common.maps.maps_datatypes import SemanticMapLayer
            except ImportError as exc:
                raise ImportError("nuPlan map provider requires nuplan-devkit") from exc
            layers = (SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR)
            point_factory = Point2D
        else:
            layers, point_factory = self.layers, self.point_factory
        ego = current_input.history.current_state[0].rear_axle
        c, s = math.cos(ego.heading), math.sin(ego.heading)
        lookup = initialization.map_api.get_proximal_map_objects(
            point_factory(ego.x, ego.y), self.radius, list(layers)
        )
        items = []
        for layer in layers:
            for obj in lookup[layer]:
                center = _resample(obj.baseline_path, self.config.lane_len, "baseline")
                left = _resample(obj.left_boundary, self.config.lane_len, "left boundary")
                right = _resample(obj.right_boundary, self.config.lane_len, "right boundary")
                # Boundaries may be stored in the opposite direction to the baseline.
                if np.linalg.norm(left[-1] - center[0]) < np.linalg.norm(left[0] - center[0]):
                    left = left[::-1]
                if np.linalg.norm(right[-1] - center[0]) < np.linalg.norm(right[0] - center[0]):
                    right = right[::-1]
                distance = np.linalg.norm(center - [ego.x, ego.y], axis=1).min()
                items.append((distance, str(obj.id), obj, center, left, right))
        items.sort(key=lambda item: (item[0], item[1]))
        statuses = {}
        for light in current_input.traffic_light_data or []:
            key = str(light.lane_connector_id)
            if key in statuses:
                raise ValueError(f"duplicate traffic-light state for lane {key}")
            statuses[key] = light.status.name
        status_index = {"GREEN": 0, "YELLOW": 1, "RED": 2, "UNKNOWN": 3}
        lanes = torch.zeros(1, self.config.lane_num, self.config.lane_len, 12)
        speed = torch.zeros(1, self.config.lane_num, 1)
        has_speed = torch.zeros(1, self.config.lane_num, 1, dtype=torch.bool)
        route = torch.zeros(1, self.config.route_num, self.config.lane_len, 12)
        route_ids = set(initialization.route_roadblock_ids)
        rotation = np.array([[c, -s], [s, c]])

        def encode(item):
            _, identifier, obj, center, left, right = item
            center, left, right = [
                (points - [ego.x, ego.y]) @ rotation for points in (center, left, right)
            ]
            delta = np.concatenate((np.diff(center, axis=0), np.zeros((1, 2))), axis=0)
            traffic = np.zeros((self.config.lane_len, 4))
            state = statuses.get(identifier, "UNKNOWN")
            if state not in status_index:
                raise ValueError(f"unknown traffic-light status {state}")
            traffic[:, status_index[state]] = 1
            value = np.concatenate((center, delta, left - center, right - center, traffic), axis=1)
            return torch.from_numpy(value.astype(np.float32))

        for index, item in enumerate(items[: self.config.lane_num]):
            _, identifier, obj, _, _, _ = item
            lanes[0, index] = encode(item)
            if obj.speed_limit_mps is not None:
                if not math.isfinite(obj.speed_limit_mps) or obj.speed_limit_mps < 0:
                    raise ValueError(f"invalid speed limit for lane {identifier}")
                speed[0, index, 0] = obj.speed_limit_mps
                has_speed[0, index, 0] = True
        route_items = [item for item in items if item[2].get_roadblock_id() in route_ids]
        for index, item in enumerate(route_items[: self.config.route_num]):
            route[0, index] = encode(item)
        return {
            "lanes": lanes,
            "lanes_speed_limit": speed,
            "lanes_has_speed_limit": has_speed,
            "route_lanes": route,
        }
