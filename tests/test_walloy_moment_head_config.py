"""The W-Ta-Cr-V-Hf-Mo campaign fine-tunes HydraGNN with the moment-size head."""

from pathlib import Path

from matsim_agents.backends.mlip.config import load_mlip_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "examples/mlip/hydragnn-walloy-moment-head.yaml"


def test_walloy_fine_tune_trains_the_moment_head(monkeypatch, tmp_path):
    monkeypatch.setenv("HYDRAGNN_DIR", str(tmp_path))
    cfg = load_mlip_config(CONFIG)
    assert cfg.backend == "hydragnn"
    assert cfg.magnetic is not None and cfg.magnetic.moment_head
    assert cfg.magnetic.magnetizable_elements == ["Cr"]
    args = cfg.fine_tune_args(
        dataset=tmp_path / "train.extxyz",
        out_dir=tmp_path / "out",
        epochs=1,
        references=tmp_path / "refs.json",
        finetune_mode="unfrozen",
        seed=0,
    )
    assert "--magnetic-moment-head" in args
    assert args[args.index("--magnetic-cutoff") + 1] == "4.5"
    assert args[args.index("--magnetic-sign-threshold") + 1] == "0.1"
    assert args[args.index("--moment-size-weight") + 1] == "1.0"
