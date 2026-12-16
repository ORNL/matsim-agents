"""Fingerprints of the QE settings behind a label.

``qe_settings_fingerprint`` keys the result caches of ``scripts/datasets/near_equilibrium_qe.py``
and is unchanged. ``qe_physics_fingerprint`` also leaves out the SCF path (mixing, iteration cap):
those change how fast pw.x reaches ``conv_thr``, not the converged result, so labels that differ
only there are the same method.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Settings that do not change the result: the binary (CPU or GPU build), its wrapper, the timeout,
# the checkpoint/restart policy (a resumed SCF reaches the same conv_thr), the FM-collapse watch,
# the SCF mixing fallback and the warm start (same conv_thr from a neighbour's converged state).
# ``kpts`` is per frame and part of the structure fingerprint instead.
NON_PHYSICS_QE_FIELDS = {
    "pw_bin",
    "pw_wrapper",
    "timeout_sec",
    "kpts",
    "checkpoint",
    "fm_collapse",
    "scf_fallback",
    "warm_start",
}

# ``extra_electrons`` keys that set the path to the SCF solution, not the solution at ``conv_thr``.
SCF_PATH_ELECTRONS = {"mixing_beta", "mixing_ndim", "mixing_mode", "electron_maxstep"}


def input_file_hashes(cfg) -> dict[str, str]:
    """Content hashes of the files the QE input is built from.

    ``model_dump`` holds only their paths and names, so an in-place edit of the template or a
    replaced UPF would otherwise leave the fingerprint unchanged. Without an explicit
    ``pseudopotentials`` mapping the backend picks a UPF from ``pseudo_dir``, so all are hashed.
    """
    from matsim_agents.core.hashing import sha256_file

    files: dict[str, Path] = {}
    for key in ("pw_template", "pseudo_manifest"):
        if getattr(cfg, key) is not None:
            files[key] = Path(getattr(cfg, key))
    pdir = Path(cfg.pseudo_dir)
    if cfg.pseudopotentials:
        upfs = sorted(set(cfg.pseudopotentials.values()))
    else:
        upfs = sorted(p.name for p in pdir.iterdir() if p.name.lower().endswith(".upf"))
    for name in upfs:
        files[f"pseudo/{name}"] = pdir / name
    return {k: sha256_file(v) for k, v in files.items()}


def qe_settings_fingerprint(cfg) -> str:
    """SHA-256 of the QE settings (see ``NON_PHYSICS_QE_FIELDS``) and input files."""
    from matsim_agents.core.hashing import sha256_json

    return sha256_json(
        {
            "settings": cfg.model_dump(mode="json", exclude=NON_PHYSICS_QE_FIELDS),
            "files": input_file_hashes(cfg),
        }
    )


def _physics_settings(cfg) -> dict[str, Any]:
    settings: dict[str, Any] = cfg.model_dump(mode="json", exclude=NON_PHYSICS_QE_FIELDS)
    settings["extra_electrons"] = {
        k: v for k, v in settings["extra_electrons"].items() if k not in SCF_PATH_ELECTRONS
    }
    if settings.get("koffset") is None:
        settings["koffset"] = [0, 0, 0]  # the backend's default
    return settings


def qe_physics_fingerprint(cfg) -> str:
    """SHA-256 of what the converged result depends on (settings fingerprint minus SCF path)."""
    from matsim_agents.core.hashing import sha256_json

    return sha256_json({"settings": _physics_settings(cfg), "files": input_file_hashes(cfg)})


def legacy_label_fingerprints(cfg) -> dict[str, str]:
    """Fingerprints that labels written between #194 and the warm_start exclusion carry.

    Those hashed ``warm_start`` too. Only a config with warm starts off maps to them: a disabled
    warm start ran exactly the current physics, so its labels are the same method. Returns
    ``{legacy hash: current physics hash}`` for both the settings and the physics fingerprint.
    """
    from matsim_agents.core.hashing import sha256_json

    if getattr(cfg, "warm_start", None) is None or cfg.warm_start.enabled:
        return {}
    fields = NON_PHYSICS_QE_FIELDS - {"warm_start"}
    files = input_file_hashes(cfg)
    settings = cfg.model_dump(mode="json", exclude=fields)
    physics = dict(settings)
    physics["extra_electrons"] = {
        k: v for k, v in physics["extra_electrons"].items() if k not in SCF_PATH_ELECTRONS
    }
    if physics.get("koffset") is None:
        physics["koffset"] = [0, 0, 0]
    current = qe_physics_fingerprint(cfg)
    return {
        sha256_json({"settings": settings, "files": files}): current,
        sha256_json({"settings": physics, "files": files}): current,
    }


def qe_physics_components(cfg) -> tuple[str, dict[str, str]] | None:
    """The physics fingerprint split into (everything but the UPFs, {element: UPF SHA-256}).

    Configs that differ only in the UPFs listed for other elements label a frame the same way;
    comparing a frame on the UPFs of its own elements lets such rounds be one method. ``None``
    without an explicit ``pseudopotentials`` mapping, where a UPF's element is not recorded.
    """
    from matsim_agents.core.hashing import sha256_file, sha256_json

    if not cfg.pseudopotentials:
        return None
    settings = _physics_settings(cfg)
    settings.pop("pseudopotentials", None)
    files = {k: v for k, v in input_file_hashes(cfg).items() if not k.startswith("pseudo/")}
    upfs = {
        element: sha256_file(Path(cfg.pseudo_dir) / name)
        for element, name in sorted(cfg.pseudopotentials.items())
    }
    return sha256_json({"settings": settings, "files": files}), upfs


def qe_label_stamp(cfg) -> dict[str, str]:
    """Both fingerprints, to record on every frame labelled under ``cfg``."""
    return {
        "qe_settings_sha256": qe_settings_fingerprint(cfg),
        "qe_physics_sha256": qe_physics_fingerprint(cfg),
    }
