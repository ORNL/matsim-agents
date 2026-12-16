import yaml

from matsim_agents.backends.dft.config import QEBackendConfig


def test_yaml_scientific_strings_become_floats():
    raw = yaml.safe_load("extra_electrons: {conv_thr: 1e-9, mixing_beta: 0.1, mixing_mode: plain}")
    assert raw["extra_electrons"]["conv_thr"] == "1e-9"
    cfg = QEBackendConfig(pw_bin="/x/pw.x", pw_wrapper="/x/w.sh", pseudo_dir="/x", **raw)
    assert cfg.extra_electrons == {"conv_thr": 1e-9, "mixing_beta": 0.1, "mixing_mode": "plain"}
