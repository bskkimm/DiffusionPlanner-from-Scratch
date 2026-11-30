"""Optional nuPlan planner boundary; scene feature extraction is not implemented.

Install a compatible nuPlan devkit in a separate environment and install this
package there. Supply a callable feature provider implementing ``FeatureProvider``.
It must convert the current SDK history, map, route and traffic lights into the
raw, batched, ego-rear-axle-frame tensors used by ``NuPlanDataset``. Map/agent
extraction, SDK version compatibility, and closed-loop fidelity are unverified;
this adapter alone is not a reproduction of the official simulator pipeline.
Pass a model with weights already loaded from a trusted checkpoint.
"""

from typing import Any, Protocol

import numpy as np
import torch

try:
    from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
    from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
    from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
        transform_predictions_to_states,
    )
    from nuplan.planning.simulation.trajectory.interpolated_trajectory import InterpolatedTrajectory
except ImportError as exc:
    raise ImportError(
        "nuPlan adapter requires a compatible nuplan-devkit installation and its dependencies"
    ) from exc

from diffusion_planner.data import normalize_observations
from diffusion_planner.sampling import sample_dpm_solver


class FeatureProvider(Protocol):
    """Build raw B=1 tensors in the current ego rear-axle frame (meters, radians).

    Input keys and padded dimensions match NuPlanDataset. Heading channels are
    cosine/sine; zeros mark padding. The provider owns history alignment, map,
    route, traffic-light and object processing, which this project does not provide.
    """

    def __call__(self, current_input: Any, initialization: Any) -> dict[str, torch.Tensor]: ...


def validate_features(features, config):
    """Reject incompatible or non-finite raw observations before model inference."""
    shapes = {
        "ego_current_state": (1, 10),
        "neighbor_agents_past": (1, config.agent_num, config.time_len, config.agent_state_dim),
        "static_objects": (1, config.static_objects_num, config.static_objects_state_dim),
        "lanes": (1, config.lane_num, config.lane_len, config.lane_state_dim),
        "lanes_speed_limit": (1, config.lane_num, 1),
        "lanes_has_speed_limit": (1, config.lane_num, 1),
        "route_lanes": (1, config.route_num, config.lane_len, config.route_state_dim),
    }
    if not isinstance(features, dict) or set(features) != set(shapes):
        raise ValueError(f"feature keys must be exactly {sorted(shapes)}")
    for name, shape in shapes.items():
        value = features[name]
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            raise ValueError(f"{name} must be a tensor with shape {shape}")
        if name == "lanes_has_speed_limit":
            if value.dtype != torch.bool:
                raise ValueError(f"{name} must be boolean")
        elif value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain finite float32 values")
    ego = features["ego_current_state"][0, :4]
    expected = ego.new_tensor([0, 0, 1, 0])
    if not torch.allclose(ego, expected, atol=1e-5, rtol=0):
        raise ValueError("ego_current_state must be at the ego-frame origin with heading zero")


class NuPlanPlanner(AbstractPlanner):
    """SDK planner using an externally supplied, independently validated feature provider."""

    def __init__(
        self,
        *,
        model,
        feature_provider: FeatureProvider,
        device="cpu",
        steps=10,
        temperature=0.5,
        interval=0.1,
        seed=42,
    ):
        if feature_provider is None or not callable(feature_provider):
            raise ValueError("a callable feature provider is required")
        if steps < 2 or not np.isfinite(temperature) or temperature < 0 or interval != 0.1:
            raise ValueError(
                "steps must be at least 2, temperature finite and nonnegative, interval 0.1 seconds"
            )
        self.model = model.to(device).eval()
        self.feature_provider = feature_provider
        self.device = torch.device(device)
        self.steps = steps
        self.temperature = temperature
        self.interval = interval
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.initialization = None

    def name(self):
        return "local_diffusion_planner"

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization):
        self.initialization = initialization

    def compute_planner_trajectory(self, current_input):
        if self.initialization is None:
            raise RuntimeError("initialize the planner before requesting a trajectory")
        cfg = self.model.config
        features = self.feature_provider(current_input, self.initialization)
        validate_features(features, cfg)
        features = normalize_observations({k: v.to(self.device) for k, v in features.items()})
        with torch.no_grad():
            encoded, output = self.model(features)
            current = output["current_states"]
            noise = (
                torch.randn(
                    (1, cfg.participant_num, cfg.future_len + 1, 4),
                    device=self.device,
                    dtype=current.dtype,
                    generator=self.generator,
                )
                * self.temperature
            )
            sample = sample_dpm_solver(
                self.model, encoded, features, current, noise, steps=self.steps
            )
            ego = self.model.normalizer.inverse(sample[:, :, 1:])[0, 0]
            poses = torch.cat((ego[:, :2], torch.atan2(ego[:, 3], ego[:, 2])[:, None]), dim=1)
        if not torch.isfinite(poses).all():
            raise ValueError("model produced non-finite trajectory poses")
        states = transform_predictions_to_states(
            poses.cpu().numpy().astype("float64"),
            current_input.history.ego_states,
            np.nextafter(cfg.future_len * self.interval, 0.0),
            self.interval,
        )
        return InterpolatedTrajectory(trajectory=states)
