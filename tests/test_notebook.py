import ast
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parents[1]
NOTEBOOK = ROOT / "notebooks" / "diffusion_planner_walkthrough.ipynb"
PACKAGE = ROOT / "src" / "diffusion_planner"
DEFINITIONS = (ast.ClassDef, ast.FunctionDef)


def code_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


def notebook_namespace():
    """Load the notebook's own definitions, without running its demonstrations."""
    namespace = {"__name__": "__main__"}
    for cell in code_cells():
        tree = ast.parse("".join(cell["source"]))
        tree.body = [
            node
            for node in tree.body
            if isinstance(node, (ast.Import, ast.ImportFrom, *DEFINITIONS))
        ]
        exec(compile(tree, cell["id"], "exec"), namespace)
    return namespace


def test_notebook_is_valid_and_compiles() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    markdown = "\n".join(
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "markdown"
    )
    code = "\n".join("".join(cell["source"]) for cell in code_cells())
    assert notebook["nbformat"] == 4
    assert len({cell["id"] for cell in notebook["cells"]}) == len(notebook["cells"])
    compile(code, str(NOTEBOOK), "exec")
    assert "inspect.getsource" not in code
    package_imports = []
    for cell in code_cells():
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "diffusion_planner" for alias in node.names)
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "diffusion_planner"
            ):
                assert cell["id"] == "local-assets-probe"
                package_imports.extend((node.module, alias.name) for alias in node.names)
    assert set(package_imports) == {
        ("diffusion_planner.data", "NuPlanDataset"),
        ("diffusion_planner.data", "normalize_observations"),
        ("diffusion_planner.checkpoint_import", "import_official_state"),
    }
    assert "Full architecture pipeline" in markdown
    assert "ARCHITECTURE MAP" in markdown
    assert "MODULE I/O CARD" in markdown
    assert "EXECUTED TENSOR LEDGER" in code
    assert "CONDITIONING INPUTS" in markdown
    assert "Mathematical formulation" in markdown
    assert r"q_t(\mathbf{x}_t" in markdown
    assert r"\operatorname{adaLN}" in markdown
    assert r"\mathcal{L}_{ego}" in markdown
    assert all(character == "\n" or ord(character) >= 32 for character in markdown)


def test_readme_documents_nuplan_preprocessing() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "## Upstream dataset and preprocessing" in readme
    assert "nuplan-v1.1/splits/trainval" in readme
    assert "~/nuplan/dataset/maps" in readme
    assert "data_process.sh" in readme
    assert "This repository does not download the dataset" in readme


def test_notebook_model_matches_package_outputs_and_gradients():
    from test_model import config, inputs

    from diffusion_planner import DiffusionPlanner

    cfg = config()
    torch.manual_seed(47)
    package_model = DiffusionPlanner(cfg).train()
    # At initialization the zero head and gates hide errors upstream of the last projection.
    with torch.no_grad():
        package_model.decoder.final_layer.proj[-1].weight.normal_(std=0.03)
        for block in package_model.decoder.blocks:
            block.adaLN_modulation[-1].weight.normal_(std=0.03)
    notebook_model = notebook_namespace()["DiffusionPlanner"](cfg).train()
    notebook_model.load_state_dict(package_model.state_dict(), strict=True)
    batch = inputs(cfg, batch=1)
    batch["neighbor_agents_past"][:, -1] = 0
    ego = torch.randn(1, cfg.future_len, 4)
    neighbors = torch.randn(1, cfg.predicted_neighbor_num, cfg.future_len, 4)
    mask = torch.zeros(1, cfg.predicted_neighbor_num, cfg.future_len, dtype=torch.bool)
    mask[:, 0, -1] = True
    torch.manual_seed(99)
    left = package_model.diffusion_loss(batch, ego, neighbors, mask)
    (left["ego_planning_loss"] + left["neighbor_prediction_loss"]).backward()
    torch.manual_seed(99)
    right = notebook_model.diffusion_loss(batch, ego, neighbors, mask)
    (right["ego_planning_loss"] + right["neighbor_prediction_loss"]).backward()
    torch.testing.assert_close(left, right)
    assert package_model.encoder.agents.type_emb.weight.grad.abs().sum() > 0
    assert package_model.decoder.blocks[0].attn.in_proj_weight.grad.abs().sum() > 0
    for (name, parameter), (other_name, other) in zip(
        package_model.named_parameters(), notebook_model.named_parameters(), strict=True
    ):
        assert name == other_name
        assert (parameter.grad is None) == (other.grad is None)
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, other.grad)

    noisy = torch.randn(1, cfg.participant_num, cfg.trajectory_dim)
    time = torch.tensor([0.37])
    with torch.no_grad():
        package_context, package_state = package_model.eval()(batch)
        notebook_context, notebook_state = notebook_model.eval()(batch)
        torch.testing.assert_close(notebook_context, package_context)
        torch.testing.assert_close(notebook_state, package_state)
        torch.testing.assert_close(
            notebook_model.denoise(noisy, time, notebook_context, batch),
            package_model.denoise(noisy, time, package_context, batch),
        )


def test_notebook_executes_in_fresh_cpu_process(tmp_path):
    cells = code_cells()
    assert all(cell["execution_count"] is None and not cell["outputs"] for cell in cells)
    script = tmp_path / "standalone.py"
    # A copy with no checkout, no project/MLflow import and no network connection.
    guard = """\
import sys
sys.modules["diffusion_planner"] = None
sys.modules["mlflow"] = None
def offline(event, args):
    if event == "socket.connect":
        raise RuntimeError("unexpected network connection")
sys.addaudithook(offline)
"""
    script.write_text(guard + "\n\n".join("".join(cell["source"]) for cell in cells))
    env = {key: value for key, value in os.environ.items() if not key.startswith("DP_NOTEBOOK_")}
    process = subprocess.run(
        [sys.executable, "-I", str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=dict(env, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES=""),
        timeout=120,
        check=True,
    )
    assert "synthetic future shape: (1, 11, 80, 4)" in process.stdout
    assert "worked ADE / last-valid FDE (m): 2.0 3.0" in process.stdout
    assert "epoch 2 recovered exactly" in process.stdout


def test_notebook_definitions_match_production_and_are_not_shadowed():
    required = {
        "config.py": ["PlannerConfig"],
        "data.py": ["encode_future", "normalize_observations"],
        "model/mixer.py": ["Mlp", "DropPath", "MixerBlock"],
        "diffusion.py": ["VPSchedule"],
        "normalizer.py": ["StateNormalizer", "ObservationNormalizer"],
        "model/encoder.py": [
            "SelfAttentionBlock",
            "AgentFusionEncoder",
            "StaticFusionEncoder",
            "LaneFusionEncoder",
            "FusionEncoder",
            "ContextEncoder",
        ],
        "model/dit.py": [
            "TimestepEmbedder",
            "modulate",
            "DiTBlock",
            "FinalLayer",
            "RouteEncoder",
            "TrajectoryDiT",
        ],
        "model/planner.py": ["DiffusionPlanner"],
        "sampling.py": ["sample_dpm_solver"],
        "guidance.py": [
            "oriented_box_distance",
            "collision_guidance_reward",
            "make_collision_score",
        ],
        "metrics.py": ["displacement_errors"],
        "training.py": [
            "train_step",
            "ExponentialMovingAverage",
            "save_checkpoint",
            "load_checkpoint",
            "dataset_identity",
            "estimate_progress",
        ],
        "train.py": ["warmup_cosine_factor"],
        "tracking.py": ["Tracker"],
    }
    definitions = [
        node
        for cell in code_cells()
        for node in ast.parse("".join(cell["source"])).body
        if isinstance(node, DEFINITIONS)
    ]
    assert all(count == 1 for count in Counter(node.name for node in definitions).values())
    local = {node.name: node for node in definitions}
    for module, names in required.items():
        package = {
            node.name: node
            for node in ast.parse((PACKAGE / module).read_text()).body
            if isinstance(node, DEFINITIONS)
        }
        for name in names:
            reference = package[name]
            if name == "normalize_observations":
                # The notebook already defined ObservationNormalizer in an earlier cell.
                reference.body = [
                    n
                    for n in reference.body
                    if not (
                        isinstance(n, ast.ImportFrom) and n.module == "diffusion_planner.normalizer"
                    )
                ]
            assert ast.dump(local[name]) == ast.dump(reference), (module, name)


def test_opt_in_dataset_and_checkpoint_use_selected_inputs(tmp_path):
    from test_model import config

    from diffusion_planner import DiffusionPlanner

    namespace = notebook_namespace()
    inspect = namespace["inspect_assets"]
    assert inspect() is None
    with pytest.raises(ValueError, match="both DP_NOTEBOOK_DATA_DIR and DP_NOTEBOOK_MANIFEST"):
        inspect(data_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="checkpoint is missing"):
        inspect(checkpoint=tmp_path / "missing.pt")

    cfg = config()
    inputs, ego, neighbors, _ = namespace["synthetic_scene"](cfg)

    def xyz_yaw(states):
        return torch.cat((states[..., :2], torch.atan2(states[..., 3:], states[..., 2:3])), -1)

    np.savez(
        tmp_path / "listed.npz",
        **{k: v[0].numpy() for k, v in inputs.items()},
        ego_agent_future=xyz_yaw(ego[0]),
        neighbor_agents_future=xyz_yaw(neighbors[0]),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(["listed.npz"]))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(asdict(cfg)))
    sample_args = {"data_dir": tmp_path, "manifest": manifest, "config_path": config_path}
    preview = inspect(**sample_args)
    assert preview == {"sample": "listed.npz", "split_size": 1, "valid_neighbor_labels": 2}

    model = DiffusionPlanner(cfg)
    parameter = model.decoder.final_layer.proj[-1].bias
    with torch.no_grad():
        parameter[::4] = 0.25  # 15 m world x after denormalizing
    checkpoint = tmp_path / "fixture.pt"
    model_state = model.state_dict()
    model_state = {**model_state, "decoder.final_layer.proj.4.bias": torch.zeros_like(parameter)}
    torch.save({"model": model_state, "ema": model.state_dict()}, checkpoint)
    result = inspect(checkpoint=checkpoint, weights="ema", **sample_args)
    assert result["ego_ade_m"] == pytest.approx(14.0)
    assert result["ego_fde_m"] == pytest.approx(13.5)
    assert result["weights"] == "ema" and result["sample"] == "listed.npz"
    local = inspect(checkpoint=checkpoint, **sample_args)
    assert local["ego_ade_m"] == pytest.approx(9.0)
    with pytest.raises(ValueError, match="does not contain selected EMA key ema_state_dict"):
        inspect(checkpoint=checkpoint, weight_format="official", weights="ema", **sample_args)
    with pytest.raises(ValueError, match="unexpected official parameter"):
        inspect(checkpoint=checkpoint, weight_format="official", **sample_args)
