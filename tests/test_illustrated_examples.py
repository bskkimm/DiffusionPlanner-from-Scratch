"""Recompute the values printed in the notebook's worked illustrations."""

import math
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from diffusion_planner import DiffusionPlanner, PlannerConfig
from diffusion_planner.data import encode_future
from diffusion_planner.diffusion import VPSchedule
from diffusion_planner.guidance import collision_guidance_reward, oriented_box_distance
from diffusion_planner.metrics import displacement_errors
from diffusion_planner.model.dit import TimestepEmbedder
from diffusion_planner.model.mixer import MixerBlock
from diffusion_planner.normalizer import StateNormalizer
from diffusion_planner.sampling import sample_dpm_solver
from diffusion_planner.training import estimate_progress

FIGURES = Path(__file__).resolve().parents[1] / "notebooks/assets/architecture"


def labels(name):
    return [node.text or "" for node in ET.parse(FIGURES / f"{name}.svg").iterfind(".//{*}text")]


def test_drawn_state_and_flattening_example():
    cfg = PlannerConfig()
    state, missing = encode_future(
        torch.tensor([[10, 4, math.pi / 2], [0, 0, 0], [0, 0, math.pi / 2]]), mask_padding=True
    )
    assert missing.tolist() == [False, True, False]
    torch.testing.assert_close(
        state, torch.tensor([[10.0, 4, 0, 1], [0, 0, 0, 0], [0, 0, 0, 1]]), atol=1e-6, rtol=0
    )
    normalized = StateNormalizer(1)(state[0].view(1, 1, 1, 4)).flatten()
    assert f"(0, {normalized[1]:.2f}, 0, 1)" in " ".join(labels("inputs"))
    indices = torch.arange(cfg.trajectory_dim).reshape(cfg.future_len + 1, 4)
    assert f"the flat index is {indices[2, 1]}." in " ".join(labels("assembly"))
    assert f"{cfg.participant_num} × {cfg.future_len + 1} × 4" in labels("assembly")


def test_drawn_mixer_trace():
    layer = MixerBlock(tokens_mlp_dim=3, channels_mlp_dim=2, drop_path_rate=0).eval()
    with torch.no_grad():
        for mlp in (layer.tokens_mlp, layer.channels_mlp):
            mlp.fc1.weight.zero_()
            mlp.fc1.bias.zero_()
            mlp.fc2.weight.zero_()
            mlp.fc2.bias.zero_()
        layer.tokens_mlp.fc1.weight[0, 2] = 1
        layer.tokens_mlp.fc1.weight[1, 2] = -1
        layer.tokens_mlp.fc2.weight[0, 0] = 0.5
        layer.tokens_mlp.fc2.weight[0, 1] = -0.5
        layer.channels_mlp.fc1.weight[0, 0] = 1
        layer.channels_mlp.fc1.weight[1, 0] = -1
        layer.channels_mlp.fc2.weight[1, 0] = 0.5
        layer.channels_mlp.fc2.weight[1, 1] = -0.5
        x = torch.tensor([[[1.0, 3], [5, 7], [2, 0]]])
        u = x + layer.tokens_mlp(layer.norm1(x).transpose(1, 2)).transpose(1, 2)
        y = layer(x)
    printed = [
        float(s.replace("−", "-"))
        for s in labels("mixer")
        if s.replace("−", "").replace(".", "", 1).isdigit()
    ]
    assert printed == pytest.approx(torch.stack([x, u, y]).flatten().tolist(), abs=1e-4)


def test_drawn_attention_and_time_features():
    query = torch.ones(1, 1, 1, 1)
    keys = torch.tensor([0, math.log(3)]).reshape(1, 1, 2, 1)
    values = torch.tensor([2.0, 6]).reshape_as(keys)
    read = F.scaled_dot_product_attention(query, keys, values)
    assert f"¼ × 2  +  ¾ × 6  =  {read.item():g}" in labels("dit")
    features = TimestepEmbedder.timestep_embedding(torch.tensor([0.5]), 256)
    assert f"cos(0.5) ≈ {features[0, 0]:.3f}" in labels("route-time")
    assert f"sin(0.5) ≈ {features[0, 128]:.3f}" in labels("route-time")
    mask = torch.tensor([True, False, True, False])
    mask[0] = False
    expected = torch.zeros(4).masked_fill(mask, -torch.inf).softmax(0)
    weights = labels("context")
    start = weights.index("Softmax weight") + 1
    assert weights[start : start + 4] == ["⅓" if w == 1 / 3 else "0" for w in expected]


def test_drawn_vp_loss_respects_the_neighbor_denominator():
    from test_model import config, inputs

    t = torch.tensor([0.25])
    value = VPSchedule().add_noise(torch.tensor([0.40]), t, torch.tensor([-0.50]))
    assert f"xₜ = α x₀ + σ ε ≈ −{abs(value.item()):.4f}" in labels("loss")

    cfg = config()
    cfg.future_len, cfg.predicted_neighbor_num = 3, 2
    planner = DiffusionPlanner(cfg)
    # The head initially predicts zero. Put the toy squared error entirely in x.
    squared = torch.tensor([[[1, 4, 1], [4, 0, 1], [0, 0, 4]]], dtype=torch.float)
    clean = torch.zeros(1, 3, 3, 4)
    clean[..., 0] = squared.sqrt()
    future = planner.normalizer.inverse(clean)
    terms = planner.diffusion_loss(
        inputs(cfg, batch=1), future[:, 0], future[:, 1:], squared[:, 1:] == 0
    )
    ego, neighbors = terms["ego_planning_loss"].item(), terms["neighbor_prediction_loss"].item()
    assert f"2 × {ego:g} + {neighbors:g} = {2 * ego + neighbors:g}" in labels("loss")


def test_drawn_solver_grid_and_second_order_update():
    class Oracle:
        def __init__(self):
            self.calls = []

        def denoise(self, x, time, encoded, inputs):
            self.calls.append((x.clone(), time.clone()))
            return torch.full_like(x, [0.2, 0.6, 0.3, 0.1][len(self.calls) - 1])

    oracle = Oracle()
    current = torch.full((1, 1, 4), 0.25, dtype=torch.float64)
    result = sample_dpm_solver(oracle, {}, {}, current, current.new_zeros((1, 1, 2, 4)), steps=3)
    times = torch.cat([t for _, t in oracle.calls])
    alpha, sigma = VPSchedule().marginal_prob(torch.ones_like(times), times)
    lam = (alpha / sigma).log()
    plate = labels("sample")
    assert [f"t {t:.3f}" for t in times] == [s for s in plate if s.startswith("t ")]
    assert [f"λ {v:.3f}".replace("-", "−") for v in lam] == [s for s in plate if s.startswith("λ ")]
    x1, x2 = [oracle.calls[i][0][0, 0, 4] for i in (1, 2)]
    recovered = (x2 - (sigma[2] / sigma[1]) * x1) / (-alpha[2] * (lam[1] - lam[2]).expm1())
    assert f"D = 0.60 + (0.60 − 0.20) / 2 = {recovered:.2f}" in plate
    for x, _ in oracle.calls:
        torch.testing.assert_close(x[..., :4], current)
    torch.testing.assert_close(result[:, :, 0], current)


def test_drawn_box_overlap_and_guidance_sign():
    ego = torch.tensor([1.67, 0, 1, 0, 6.176, 3.297])
    neighbor = torch.tensor([1.67, 3, 1, 0, 5, 3])
    gap = oriented_box_distance(ego, neighbor).item()
    assert f"= −{abs(gap):.4f} m" in labels("guidance")
    physical = torch.zeros(1, 2, 3, 4)
    physical[..., 2] = 1
    physical[:, 1, :, :2] = neighbor[:2]
    physical.requires_grad_()
    dims = torch.tensor([[[4.0, 2]]])
    mask = torch.zeros(1, 1, dtype=torch.bool)
    for t, active in [(0.05, True), (0.2, False)]:
        reward = collision_guidance_reward(physical, dims, mask, torch.tensor([t]))
        gradient = torch.autograd.grad(reward.sum(), physical)[0]
        if active:
            assert (gradient[:, 0, 1:, 1] < 0).all()
        else:
            assert gradient.count_nonzero() == 0
        assert gradient[:, 1].count_nonzero() == 0


def test_drawn_displacement_and_eta():
    target = torch.tensor([[0, 0], [2, 0], [4, 0], [6, 0]], dtype=torch.float)
    forecast = target.clone()
    forecast[:, 1] = torch.arange(1, 5)
    valid = torch.tensor([True, False, True, False])
    ade, fde = displacement_errors(forecast, target, valid)
    assert f"ADE  (1 + 3) / 2 = {ade:g} m" in labels("metrics")
    assert f"FDE  at step 3 = {fde:g} m" in labels("metrics")
    progress = estimate_progress(
        start_epoch=6,
        completed_epoch=8,
        total_epochs=10,
        elapsed_seconds=24,
        now=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    assert f"24 s / 2 × 2 = {progress['remaining_seconds']:g} s" in labels("recovery")
    assert not progress["provisional"]
