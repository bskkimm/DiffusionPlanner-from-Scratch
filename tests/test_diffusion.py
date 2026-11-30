import torch

from diffusion_planner.diffusion import VPSchedule


def test_vp_schedule_boundaries_and_broadcast():
    schedule = VPSchedule()
    x = torch.ones(2, 3, 4, 4)
    times = torch.tensor([0.0, 1.0])
    mean, std = schedule.marginal_prob(x, times)
    torch.testing.assert_close(mean[0], x[0])
    assert std.shape == (2, 1, 1, 1)
    assert std[0].item() == 0
    assert 0.99 < std[1].item() < 1
    torch.testing.assert_close(mean[1, 0, 0, 0], torch.exp(torch.tensor(-5.025)))


def test_loss_handles_all_missing_neighbor_labels():
    from test_model import config, inputs

    from diffusion_planner import DiffusionPlanner

    cfg = config()
    model = DiffusionPlanner(cfg)
    losses = model.diffusion_loss(
        inputs(cfg),
        torch.randn(2, cfg.future_len, 4),
        torch.zeros(2, cfg.predicted_neighbor_num, cfg.future_len, 4),
        torch.ones(2, cfg.predicted_neighbor_num, cfg.future_len, dtype=torch.bool),
    )
    assert losses["neighbor_prediction_loss"].item() == 0
    losses["ego_planning_loss"].backward()
    assert torch.isfinite(losses["ego_planning_loss"])


def test_vp_schedule_matches_pinned_upstream_fixture():
    """CPU float32 VPSDE_linear, beta_min=0.1, beta_max=20, t=[.001,.5,1]."""
    values = torch.arange(12, dtype=torch.float32).reshape(3, 1, 1, 4)
    mean, std = VPSchedule().marginal_prob(values, torch.tensor([0.001, 0.5, 1.0]))
    expected_mean = torch.tensor(
        [
            0.0,
            0.9999450445,
            1.9998900890,
            2.9998350143,
            1.1247315407,
            1.4059144258,
            1.6870973110,
            1.9682801962,
            0.0525726862,
            0.0591442734,
            0.0657158569,
            0.0722874403,
        ]
    ).reshape_as(mean)
    torch.testing.assert_close(mean, expected_mean, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(
        std.flatten(),
        torch.tensor([0.0104866857, 0.9596542120, 0.9999783635]),
        rtol=1e-6,
        atol=1e-7,
    )


def test_diffusion_loss_matches_pinned_upstream_fixture():
    """Compare both objectives and a model gradient with partial/empty labels."""
    from types import MethodType

    from test_model import config

    from diffusion_planner import DiffusionPlanner

    inputs = {
        "ego_current_state": torch.tensor([[0.2, 0.1, 1.0, 0.0]]),
        "neighbor_agents_past": torch.tensor([[[[0.3, 0.1, 1.0, 0.0]], [[0.0, 0.0, 0.0, 0.0]]]]),
    }
    ego = torch.tensor([[[2.0, 1.0, 1.0, 0.0], [4.0, 2.0, 0.0, 1.0], [6.0, 3.0, 1.0, 0.0]]])
    neighbors = torch.tensor(
        [
            [
                [[3.0, 1.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0], [5.0, 2.0, 0.0, 1.0]],
                [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
            ]
        ]
    )
    mask = ~neighbors.ne(0).any(-1)
    fixtures = {
        ("x_start", False): (0.8032465577, 0.6570080519, -0.2910955548),
        ("x_start", True): (0.8032465577, 0.0, 0.1884058714),
        ("score", False): (7.6328988075, 4.1724567413, 6.5667862892),
        ("score", True): (7.6328988075, 0.0, 4.1945323944),
    }
    for (kind, empty), expected in fixtures.items():
        cfg = config()
        cfg.predicted_neighbor_num = 2
        cfg.future_len = 3
        cfg.diffusion_model_type = kind
        model = DiffusionPlanner(cfg)
        model.fixture_weight = torch.nn.Parameter(torch.tensor(0.37))

        def fake_forward(self, batch):
            return {}, {
                "score": batch["sampled_trajectories"] * self.fixture_weight
                + batch["diffusion_time"][:, None, None, None] * 0.1
            }

        model.forward = MethodType(fake_forward, model)
        torch.manual_seed(197)
        losses = model.diffusion_loss(
            inputs, ego, neighbors, torch.ones_like(mask) if empty else mask
        )
        (losses["ego_planning_loss"] + losses["neighbor_prediction_loss"]).backward()
        actual = torch.stack(
            (
                losses["ego_planning_loss"],
                losses["neighbor_prediction_loss"],
                model.fixture_weight.grad,
            )
        )
        torch.testing.assert_close(actual, torch.tensor(expected), rtol=2e-6, atol=2e-6)
