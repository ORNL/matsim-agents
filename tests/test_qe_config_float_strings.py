import yaml

from matsim_agents.backends.dft.config import QEBackendConfig


def test_yaml_scientific_strings_become_floats():
    raw = yaml.safe_load("extra_electrons: {conv_thr: 1e-9, mixing_beta: 0.1, mixing_mode: plain}")
    assert raw["extra_electrons"]["conv_thr"] == "1e-9"
    cfg = QEBackendConfig(pw_bin="/x/pw.x", pw_wrapper="/x/w.sh", pseudo_dir="/x", **raw)
    assert cfg.extra_electrons == {"conv_thr": 1e-9, "mixing_beta": 0.1, "mixing_mode": "plain"}


def test_character_keys_keep_numeric_looking_strings():
    raw = yaml.safe_load(
        "extra_control: {prefix: '1e3'}\n"
        "extra_system: {starting_magnetization(2): 1e-1}\n"
        "extra_electrons: {diago_thr_init: 1e-4}"
    )
    cfg = QEBackendConfig(pw_bin="/x/pw.x", pw_wrapper="/x/w.sh", pseudo_dir="/x", **raw)
    assert cfg.extra_control == {"prefix": "1e3"}
    assert cfg.extra_system == {"starting_magnetization(2)": 0.1}
    assert cfg.extra_electrons == {"diago_thr_init": 1e-4}
