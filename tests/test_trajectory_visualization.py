import torch

from scripts.watch_trajectory_scenarios import advance_closed_loop_inputs


def test_advance_closed_loop_inputs_moves_state_and_reframes_map():
    ego = torch.tensor([[0, 0, 1, 0, 10, 0, 0, 0, 0, 0]], dtype=torch.float32)
    agents = torch.zeros(1, 1, 2, 11)
    agents[0, 0, -1] = torch.tensor([5, 0, 1, 0, 0, 0, 2, 4, 1, 0, 0])
    static = torch.zeros(1, 1, 10)
    static[0, 0] = torch.tensor([2, 0, 1, 0, 2, 4, 0, 0, 0, 1])
    lanes = torch.zeros(1, 1, 2, 12)
    lanes[0, 0, 0] = torch.tensor([2, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 1])
    inputs = {
        "ego_current_state": ego,
        "neighbor_agents_past": agents,
        "static_objects": static,
        "lanes": lanes,
        "lanes_speed_limit": torch.zeros(1, 1, 1),
        "lanes_has_speed_limit": torch.zeros(1, 1, 1, dtype=torch.bool),
        "route_lanes": lanes.clone(),
    }
    # Advance one meter and rotate ninety degrees in 0.1 seconds.
    decoded = torch.tensor([[[[1, 0, 0, 1]], [[5, 0, 1, 0]]]], dtype=torch.float32)

    actual = advance_closed_loop_inputs(inputs, decoded, 0.1)

    torch.testing.assert_close(
        actual["ego_current_state"][0, :4], torch.tensor([0, 0, 1, 0], dtype=torch.float32)
    )
    torch.testing.assert_close(
        actual["ego_current_state"][0, 4:6],
        torch.tensor([0, -10], dtype=torch.float32),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        actual["neighbor_agents_past"][0, 0, -1, :2],
        torch.tensor([0, -4], dtype=torch.float32),
        atol=1e-5,
        rtol=0,
    )
    torch.testing.assert_close(
        actual["lanes"][0, 0, 0, :2], torch.tensor([0, -1], dtype=torch.float32), atol=1e-5, rtol=0
    )
    torch.testing.assert_close(
        inputs["ego_current_state"][0, :4], torch.tensor([0, 0, 1, 0], dtype=torch.float32)
    )
