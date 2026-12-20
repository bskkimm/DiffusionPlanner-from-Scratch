"""Check that the pilot rejects data the released configuration cannot load."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location(
    "compact_pilot", Path(__file__).resolve().parents[1] / "scripts/prepare_compact_pilot.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample():
    return {
        "ego_current_state": np.zeros(10, dtype=np.float32),
        "ego_agent_future": np.zeros((80, 3), dtype=np.float32),
        "neighbor_agents_past": np.zeros((32, 21, 11), dtype=np.float32),
        "neighbor_agents_future": np.zeros((32, 80, 3), dtype=np.float32),
        "static_objects": np.zeros((5, 10), dtype=np.float32),
        "lanes": np.zeros((70, 20, 12), dtype=np.float32),
        "lanes_speed_limit": np.zeros((70, 1), dtype=np.float32),
        "lanes_has_speed_limit": np.zeros((70, 1), dtype=bool),
        "route_lanes": np.zeros((25, 20, 12), dtype=np.float32),
    }


def test_sample_validation_rejects_missing_shapes_and_nonfinite_values(tmp_path):
    path = tmp_path / "sample.npz"
    data = sample()
    np.savez(path, **data)
    module.validate_sample(path)
    data["neighbor_agents_future"] = np.zeros((32, 79, 3), dtype=np.float32)
    np.savez(path, **data)
    with pytest.raises(ValueError, match="neighbor_agents_future"):
        module.validate_sample(path)
    data = sample()
    data["lanes"][0, 0, 0] = np.nan
    np.savez(path, **data)
    with pytest.raises(ValueError, match="lanes"):
        module.validate_sample(path)
    del data["ego_current_state"]
    np.savez(path, **data)
    with pytest.raises(ValueError, match="ego_current_state"):
        module.validate_sample(path)
