import pytest

from diffusion_planner.train import main, warmup_cosine_factor


def test_warmup_cosine_schedule_reaches_and_holds_floor():
    factors = [
        warmup_cosine_factor(step, warmup_steps=4, decay_steps=4, min_factor=0.1)
        for step in (0, 1, 4, 6, 8, 9, 100)
    ]
    assert factors == pytest.approx([0.1, 0.325, 1.0, 0.55, 0.1, 0.1, 0.1])


def test_decay_requires_update_based_warmup():
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "--data-dir",
                "unused",
                "--manifest",
                "unused",
                "--output",
                "unused",
                "--epochs",
                "1",
                "--decay-steps",
                "5",
            ]
        )
    assert exc.value.code == 2
