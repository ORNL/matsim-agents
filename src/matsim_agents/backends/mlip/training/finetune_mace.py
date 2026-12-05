##############################################################################
# Copyright (c) 2026, Oak Ridge National Laboratory                          #
# All rights reserved.                                                       #
#                                                                            #
# This file is part of MATSIM-AGENTS and is distributed under a BSD 3-clause #
# license. For the licensing terms see the LICENSE file in the top-level     #
# directory.                                                                 #
#                                                                            #
# SPDX-License-Identifier: BSD-3-Clause                                      #
##############################################################################

"""Fine-tune a MACE foundation model on an AL-collected DFT dataset.

This turns an extended-XYZ dataset (as written by
:func:`matsim_agents.workflows.active_learning.trainer.append_frames_to_extxyz`) into a
fine-tuned ``mace_finetuned.model`` that
:func:`matsim_agents.backends.mlip.calculator.build_mace_calculator` can load
via ``family="checkpoint"``.

All MACE versions are fine-tunable behind the same entry point -- the base model
is selected exactly as for inference (see
:class:`matsim_agents.backends.mlip.config.MACEConfig`):

* ``family="mace_mp"`` with ``base_model in {small, medium, large}`` (or a
  release tag / URL) -- Materials Project inorganic foundation models;
* ``family="mace_off"`` with the same size variants -- organic-molecule models;
* ``family="checkpoint"`` with ``base_model`` a local ``.model`` path -- continue
  fine-tuning an already-adapted checkpoint.

A curated set of variants is also exposed through :data:`MACE_MODELS`, so a
launcher can iterate "all versions" by model id.

Method (matches allaffa/HydraGNN_GFM_FineTuning4Materials @ ``uma-sota-comparison``)
------------------------------------------------------------------------------------
Fine-tuning is delegated to MACE's own ``mace_run_train`` entry point (run as a
subprocess), following the reference recipe of that benchmark pipeline::

    mace_run_train --foundation_model <ckpt> --loss ef --E0s foundation
      --multiheads_finetuning False
      --default_dtype float64 --lr <lr> --max_num_epochs <N> --batch_size 4
      --ema --ema_decay 0.995 --amsgrad --clip_grad 10.0 --weight_decay <wd>
      [--lora True --lora_rank <r> --lora_alpha <a>]
      [--loss stress --compute_stress True --stress_key REF_stress]

with two differences. Energy labels are first put on the foundation model's
energy scale with the elemental DFT references
(:mod:`matsim_agents.data.energy_alignment`), so the foundation's atomic
energies (``--E0s foundation``) stay valid; the reference recipe's
``--E0s average`` refits them from the training set, which cannot separate the
elements when the AL data cover few compositions. When every frame carries a
DFT stress, stress is trained as well.

Defaults follow the reference: naive full fine-tune uses ``lr=1e-3`` for 50
epochs; LoRA (parameter-efficient, mitigates catastrophic forgetting) uses
``lr=5e-3`` for 10 epochs with ``rank=4, alpha=1.0``.

The produced ``.model`` file is a pickled MACE module; it is copied to
``mace_finetuned.model`` and reloads through the ordinary
``MACECalculator(model_paths=[...])`` path used by ``family="checkpoint"``.
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import get_args

import numpy as np

from matsim_agents.backends.mlip.config import MACEConfig, MACEFamily
from matsim_agents.backends.mlip.training.cost import CostReport, GpuMemorySampler, track_cost
from matsim_agents.backends.mlip.training.finetune_uma import (
    _load_training_frames,
    _reference_energy,
    _reference_forces,
    split_indices,
)
from matsim_agents.core.hashing import sha256_file
from matsim_agents.core.seeding import seed_process, stream_seed
from matsim_agents.data.energy_alignment import energy_alignment

log = logging.getLogger(__name__)

# Foundation families MACE ships; "checkpoint" continues from a local .model.
_MACE_FAMILIES = set(get_args(MACEFamily))

# Reference recipe defaults (run_mace_finetune.py): naive vs. LoRA fine-tune.
_NAIVE_DEFAULTS = {"lr": 1e-3, "epochs": 50}
_LORA_DEFAULTS = {"lr": 5e-3, "epochs": 10, "rank": 4, "alpha": 1.0}

_DTYPE_MAP = {"fp32": "float32", "fp64": "float64", None: "float64"}

# Curated MACE foundation variants (mirrors the reference utils/mace_calculator.py
# MACE_MODELS registry). A launcher can iterate these ids to fine-tune "all
# versions". Organic-checkpoint variants that require a local .model file
# (e.g. MACE-OFF polar/omol checkpoints) are reached via family="checkpoint"
# with an explicit path rather than being hard-coded here.
MACE_MODELS: dict[str, dict[str, str]] = {
    "mace_mp_small": {"family": "mace_mp", "model": "small", "label": "MACE-MP-0 small"},
    "mace_mp_medium": {"family": "mace_mp", "model": "medium", "label": "MACE-MP-0 medium"},
    "mace_mp_large": {"family": "mace_mp", "model": "large", "label": "MACE-MP-0 large"},
    "mace_mp_small_0b": {"family": "mace_mp", "model": "small-0b", "label": "MACE-MP-0b small"},
    "mace_mp_medium_0b": {"family": "mace_mp", "model": "medium-0b", "label": "MACE-MP-0b medium"},
    "mace_mp_small_0b2": {"family": "mace_mp", "model": "small-0b2", "label": "MACE-MP-0b2 small"},
    "mace_mp_medium_0b2": {
        "family": "mace_mp",
        "model": "medium-0b2",
        "label": "MACE-MP-0b2 medium",
    },
    "mace_mp_large_0b2": {"family": "mace_mp", "model": "large-0b2", "label": "MACE-MP-0b2 large"},
    "mace_mp_medium_0b3": {
        "family": "mace_mp",
        "model": "medium-0b3",
        "label": "MACE-MP-0b3 medium",
    },
    "mace_mpa_medium": {"family": "mace_mp", "model": "medium-mpa-0", "label": "MACE-MPA-0 medium"},
    "mace_omat_small": {"family": "mace_mp", "model": "small-omat-0", "label": "MACE-OMAT-0 small"},
    "mace_omat_medium": {
        "family": "mace_mp",
        "model": "medium-omat-0",
        "label": "MACE-OMAT-0 medium",
    },
    "mace_matpes_pbe": {
        "family": "mace_mp",
        "model": "mace-matpes-pbe-0",
        "label": "MACE-MATPES PBE",
    },
    "mace_matpes_r2scan": {
        "family": "mace_mp",
        "model": "mace-matpes-r2scan-0",
        "label": "MACE-MATPES r2SCAN",
    },
    "mace_off_small": {"family": "mace_off", "model": "small", "label": "MACE-OFF23 small"},
    "mace_off_medium": {"family": "mace_off", "model": "medium", "label": "MACE-OFF23 medium"},
    "mace_off_large": {"family": "mace_off", "model": "large", "label": "MACE-OFF23 large"},
    "mace_omol_extra_large": {
        "family": "mace_omol",
        "model": "extra_large",
        "label": "MACE-OMOL-0 extra large",
    },
    "mace_polar_small": {
        "family": "mace_polar",
        "model": "polar-1-s",
        "label": "MACE-Polar-1 small",
    },
    "mace_polar_medium": {
        "family": "mace_polar",
        "model": "polar-1-m",
        "label": "MACE-Polar-1 medium",
    },
    "mace_polar_large": {
        "family": "mace_polar",
        "model": "polar-1-l",
        "label": "MACE-Polar-1 large",
    },
    "mace_anicc": {"family": "mace_anicc", "model": "default", "label": "MACE ANI-CC"},
}


# --------------------------------------------------------------------------- #
# Foundation-model + dataset preparation                                      #
# --------------------------------------------------------------------------- #


def _base_calculator(family: str, base_model: str, *, precision: str | None):
    """The base model as an ASE calculator on the CPU (without dispersion)."""
    import os

    from matsim_agents.backends.mlip.calculator import build_mace_calculator
    from matsim_agents.backends.mlip.config import MACEConfig

    local = os.path.isfile(base_model)
    mcfg = MACEConfig(
        family="checkpoint" if local else family,  # type: ignore[arg-type]
        model=str(Path(base_model).resolve()) if local else base_model,
        device="cpu",
        precision=precision,  # type: ignore[arg-type]
        dispersion=False,
    )
    return build_mace_calculator(mcfg, enable_mc_dropout=False)


def _resolve_foundation_model_file(base_model: str, calculator, *, work_dir: Path) -> str:
    """Return a local ``.model`` path for ``mace_run_train --foundation_model``.

    A local checkpoint path is returned as-is. Otherwise the module of the base
    model's calculator (which downloads/caches it) is serialised to
    ``foundation.model`` so ``mace_run_train`` can consume it uniformly across
    families/machines.
    """
    import os

    import torch

    if os.path.isfile(base_model):
        return str(Path(base_model).resolve())
    models = getattr(calculator, "models", None)
    module = models[0] if models else getattr(calculator, "model", None)
    if module is None:
        raise RuntimeError("Could not obtain the MACE foundation module to seed fine-tuning.")
    foundation = Path(work_dir) / "foundation.model"
    torch.save(module.to("cpu"), str(foundation))
    log.info("Seeded foundation model %s -> %s", base_model, foundation)
    return str(foundation)


def _write_xyz_splits(
    frames: list,
    energies: list[float],
    work_dir: Path,
    *,
    seed: int,
    val_fraction: float = 0.1,
    n_validation: int | None = None,
) -> tuple[Path, Path, int, int, bool]:
    """Write ``train.xyz`` / ``val.xyz`` with ``REF_energy`` / ``REF_forces`` keys.

    ``mace_run_train`` reads labels from the extended-XYZ ``info``/``arrays``
    fields named by ``--energy_key`` / ``--forces_key``, so we materialise those
    keys explicitly; ``energies`` are the (aligned) energy labels. With
    ``n_validation`` the last that many frames are the validation set (a
    dataset split's validation partition); otherwise ``val_fraction`` of the
    frames is held out at random. ``REF_stress`` is written when every frame has
    a stress. Returns
    ``(train_xyz, val_xyz, n_train, n_val, with_stress)``.
    """
    from ase.io import write as ase_write

    stresses = [_reference_stress(a) for a in frames]
    with_stress = all(stress is not None for stress in stresses)
    if n_validation is not None:
        val_idx = set(range(len(frames) - n_validation, len(frames)))
    else:
        _train, val_index = split_indices(len(frames), val_fraction=val_fraction, seed=seed)
        val_idx = set(val_index)

    train_atoms, val_atoms = [], []
    for i, (a, e) in enumerate(zip(frames, energies, strict=True)):
        f = _reference_forces(a)
        a2 = a.copy()
        a2.calc = None  # never serialise a live calculator into the training XYZ
        a2.info["REF_energy"] = float(e)
        a2.arrays["REF_forces"] = np.asarray(f, dtype=float)
        if with_stress:
            a2.info["REF_stress"] = stresses[i]
        a2.info.setdefault("charge", 0)
        a2.info.setdefault("spin", 1)
        (val_atoms if i in val_idx else train_atoms).append(a2)

    train_xyz = Path(work_dir) / "train.xyz"
    val_xyz = Path(work_dir) / "val.xyz"
    ase_write(str(train_xyz), train_atoms, format="extxyz")
    ase_write(str(val_xyz), val_atoms, format="extxyz")
    return train_xyz, val_xyz, len(train_atoms), len(val_atoms), with_stress


def _reference_stress(atoms) -> np.ndarray | None:
    """The DFT stress label: from ``info`` or, as ASE reads extxyz, the calculator."""
    for key in ("REF_stress", "stress"):
        if key in atoms.info:
            return np.asarray(atoms.info[key], dtype=float)
    results = getattr(atoms.calc, "results", None) or {}
    if "stress" in results:
        return np.asarray(results["stress"], dtype=float)
    return None


def _model_energy(calculator, atoms) -> float:
    probe = atoms.copy()
    probe.calc = calculator
    return float(probe.get_potential_energy())


# --------------------------------------------------------------------------- #
# mace_run_train driver                                                       #
# --------------------------------------------------------------------------- #


def _mace_run_train_cmd() -> list[str]:
    """Locate the ``mace_run_train`` console entry point (or fall back to -m)."""
    exe = Path(sys.executable).parent / "mace_run_train"
    if exe.exists():
        return [str(exe)]
    return [sys.executable, "-m", "mace.cli.run_train"]


def _run_mace_train(
    *,
    foundation: str,
    train_xyz: Path,
    val_xyz: Path,
    run_name: str,
    work_dir: Path,
    model_dir: Path,
    device: str,
    dtype: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    lora: bool,
    lora_rank: int,
    lora_alpha: float,
    seed: int,
    with_stress: bool = False,
) -> None:
    """Invoke ``mace_run_train`` with the fine-tuning recipe (module docstring)."""
    cmd = [
        *_mace_run_train_cmd(),
        "--name",
        run_name,
        "--foundation_model",
        foundation,
        "--train_file",
        str(train_xyz),
        "--valid_file",
        str(val_xyz),
        "--energy_key",
        "REF_energy",
        "--forces_key",
        "REF_forces",
        "--loss",
        "stress" if with_stress else "ef",
        # Labels are aligned to the foundation's scale, so its atomic energies hold.
        "--E0s",
        "foundation",
        # No replay of pretraining data: compute nodes are offline.
        "--multiheads_finetuning",
        "False",
        "--lr",
        str(lr),
        "--max_num_epochs",
        str(epochs),
        "--batch_size",
        str(batch_size),
        "--valid_batch_size",
        str(batch_size),
        "--device",
        device,
        "--default_dtype",
        dtype,
        "--work_dir",
        str(work_dir),
        "--model_dir",
        str(model_dir),
        "--checkpoints_dir",
        str(work_dir / "checkpoints"),
        "--results_dir",
        str(work_dir / "results"),
        "--compute_stress",
        str(with_stress),
        "--log_level",
        "WARNING",
        "--seed",
        str(stream_seed(seed, "mace_run_train")),
    ]
    if with_stress:
        cmd += ["--stress_key", "REF_stress"]
    if lora:
        cmd += ["--lora", "True", "--lora_rank", str(lora_rank), "--lora_alpha", str(lora_alpha)]
    cmd += [
        "--ema",
        "--ema_decay",
        "0.995",
        "--amsgrad",
        "--clip_grad",
        "10.0",
        "--weight_decay",
        str(weight_decay),
    ]
    log.info("Running mace_run_train: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def _select_trained_model(model_dir: Path, run_name: str) -> Path:
    """Pick the fine-tuned ``.model`` file that ``mace_run_train`` produced."""
    exact = model_dir / f"{run_name}.model"
    if exact.exists():
        return exact
    candidates = sorted(model_dir.glob("*.model"))
    if not candidates:
        raise RuntimeError(f"mace_run_train produced no .model file in {model_dir}")
    # Prefer the plain (non-compiled) checkpoint for portable reloading.
    non_compiled = [c for c in candidates if "compiled" not in c.name]
    return (non_compiled or candidates)[0]


# --------------------------------------------------------------------------- #
# Public entry point                                                          #
# --------------------------------------------------------------------------- #


def finetune_mace(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    elemental_reference_manifest: str | Path,
    family: str | None = None,
    base_model: str | None = None,
    model_id: str | None = None,
    precision: str | None = "fp64",
    epochs: int | None = None,
    batch_size: int = 4,
    lr: float | None = None,
    lora: bool = False,
    lora_rank: int | None = None,
    lora_alpha: float | None = None,
    weight_decay: float = 0.0,
    seed: int,
    device: str | None = None,
    run: bool = True,
    # mace_run_train handles parameter-efficient freezing through LoRA; a plain
    # freeze_backbone request is rejected with a warning below.
    freeze_backbone: bool = False,
    validation_dataset: str | Path | None = None,
) -> Path:
    """Fine-tune a MACE foundation model and return the checkpoint path.

    ``family`` + ``base_model`` (or a :data:`MACE_MODELS` ``model_id``) select the
    MACE version. Fine-tuning is delegated to ``mace_run_train`` (module
    docstring); pass ``lora=True`` for the parameter-efficient variant. Energy
    labels are aligned to the base model's scale with the elemental DFT
    references of ``elemental_reference_manifest``; the alignment is written to
    ``energy-alignment.json`` beside the checkpoint. ``validation_dataset``
    (a dataset split's validation partition) replaces the random hold-out.

    The returned ``mace_finetuned.model`` reloads through
    :func:`matsim_agents.backends.mlip.calculator.build_mace_calculator`
    (``family="checkpoint"``). When ``run`` is False the dataset is loaded and
    validated but no training/checkpoint write occurs; the intended checkpoint
    path is still returned.
    """
    import torch

    if model_id is not None:
        if model_id not in MACE_MODELS:
            raise ValueError(f"model_id must be one of {sorted(MACE_MODELS)}, got {model_id!r}")
        family = MACE_MODELS[model_id]["family"]
        base_model = MACE_MODELS[model_id]["model"]

    if family is not None and family not in _MACE_FAMILIES:
        raise ValueError(f"family must be one of {sorted(_MACE_FAMILIES)}, got {family!r}")
    selection = MACEConfig(
        **{
            key: value
            for key, value in {"family": family, "model": base_model}.items()
            if value is not None
        }
    )
    family, base_model = selection.family, selection.model

    _recipe = _LORA_DEFAULTS if lora else _NAIVE_DEFAULTS
    epochs = int(epochs if epochs is not None else _recipe["epochs"])
    lr = float(lr if lr is not None else _recipe["lr"])
    lora_rank = int(lora_rank if lora_rank is not None else _LORA_DEFAULTS["rank"])
    lora_alpha = float(lora_alpha if lora_alpha is not None else _LORA_DEFAULTS["alpha"])
    dtype = _DTYPE_MAP[precision]

    if freeze_backbone and not lora:
        log.warning(
            "freeze_backbone=True is ignored by the mace_run_train path; use lora=True "
            "for parameter-efficient fine-tuning."
        )

    seed_process(seed, "training")
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    dest_ckpt = output_dir / "mace_finetuned.model"

    dev = (device or ("cuda" if torch.cuda.is_available() else "cpu")).lower()
    if dev.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA requested but unavailable; falling back to CPU.")
        dev = "cpu"
    mace_device = "cuda" if dev.startswith("cuda") else "cpu"

    train_atoms = _load_training_frames(dataset_path, elemental_reference_manifest)
    n_validation = None
    if validation_dataset is not None:
        validation = _load_training_frames(
            validation_dataset, elemental_reference_manifest, minimum=1
        )
        n_validation = len(validation)
        train_atoms = train_atoms + validation
    log.info(
        "MACE fine-tune: %d frames (family=%s, base=%s, lora=%s, device=%s)",
        len(train_atoms),
        family,
        base_model,
        lora,
        mace_device,
    )

    if not run:
        log.info("run=False; loaded %d frames (training skipped)", len(train_atoms))
        return dest_ckpt

    work_dir = output_dir / "mace_run_train"
    model_dir = work_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    base = _base_calculator(family, base_model, precision=precision)
    alignment = energy_alignment(
        elemental_reference_manifest,
        {symbol for atoms in train_atoms for symbol in atoms.get_chemical_symbols()},
        lambda atoms: _model_energy(base, atoms),
        base_model=base_model,
    )
    alignment.source_dataset_sha256 = sha256_file(dataset_path)
    alignment.finetune = {
        "backend": "mace",
        "family": family,
        "base_model": base_model,
        "protocol": "mace_run_train-lora" if lora else "mace_run_train",
        "e0s": "foundation",
        "lora": bool(lora),
    }
    energies = [alignment.aligned_energy(a, _reference_energy(a)) for a in train_atoms]
    foundation = _resolve_foundation_model_file(base_model, base, work_dir=work_dir)
    train_xyz, val_xyz, n_train, n_val, with_stress = _write_xyz_splits(
        train_atoms, energies, work_dir, seed=seed, n_validation=n_validation
    )
    run_name = re.sub(r"[^0-9A-Za-z_]+", "_", f"mace_ft_{family}_{Path(base_model).name}")
    if lora:
        run_name += "_lora"

    report = CostReport(
        model_backend="mace",
        dataset_label=Path(dataset_path).parent.name or Path(dataset_path).stem,
        base_model=f"{family}:{base_model}",
        dataset_path=str(Path(dataset_path).resolve()),
        n_train_frames=n_train,
        n_val_frames=n_val,
        epochs=int(epochs),
        num_gpus=1 if mace_device == "cuda" else 0,
        device=mace_device.upper(),
        extra={
            "family": family,
            "base_model": base_model,
            "model_id": model_id,
            "precision": precision or "fp64",
            "protocol": "mace_run_train-lora" if lora else "mace_run_train",
            "lr": float(lr),
            "batch_size": int(batch_size),
            "weight_decay": float(weight_decay),
            "lora": bool(lora),
            "lora_rank": int(lora_rank) if lora else None,
            "lora_alpha": float(lora_alpha) if lora else None,
            "ema_decay": 0.995,
            "clip_grad": 10.0,
            "amsgrad": True,
            "loss": "stress" if with_stress else "ef",
            "e0s": "foundation",
            "energy_alignment": alignment.convention,
        },
    )
    sampler = GpuMemorySampler(enabled=mace_device == "cuda")
    with sampler, track_cost(report):
        _run_mace_train(
            foundation=foundation,
            train_xyz=train_xyz,
            val_xyz=val_xyz,
            run_name=run_name,
            work_dir=work_dir,
            model_dir=model_dir,
            device=mace_device,
            dtype=dtype,
            epochs=int(epochs),
            batch_size=int(batch_size),
            lr=float(lr),
            weight_decay=float(weight_decay),
            lora=bool(lora),
            lora_rank=int(lora_rank),
            lora_alpha=float(lora_alpha),
            seed=seed,
            with_stress=with_stress,
        )
    if sampler.peak_gb:
        report.peak_gpu_mem_gb = round(sampler.peak_gb, 3)
    report.write(output_dir / "cost.json")

    produced = _select_trained_model(model_dir, run_name)
    # The .model is a pickled MACE module; MACECalculator reloads it with
    # map_location=<device>, so a straight copy is portable across GPUs/machines.
    shutil.copy(str(produced), str(dest_ckpt))
    alignment.write(output_dir)
    log.info(
        "MACE fine-tune complete -> %s (%.1fs, %.4f GPU-h)",
        dest_ckpt,
        report.wall_time_s,
        report.gpu_hours,
    )
    return dest_ckpt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True, help="AL-collected extxyz dataset.")
    parser.add_argument("--output-dir", required=True, help="Work/output directory.")
    parser.add_argument(
        "--elemental-reference-manifest",
        required=True,
        help="Elemental DFT references that put the labels on the base model's energy scale.",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        choices=sorted(MACE_MODELS),
        help="Curated MACE variant id (overrides --family/--base-model).",
    )
    parser.add_argument(
        "--family",
        default=None,
        choices=sorted(_MACE_FAMILIES),
        help="MACE foundation-loader family or checkpoint (default: MACEConfig's).",
    )
    parser.add_argument(
        "--base-model",
        default=None,
        help=(
            "Size/variant (small|medium|large, or a release tag/URL), "
            "or a .model path for family=checkpoint."
        ),
    )
    parser.add_argument(
        "--precision", default="fp64", choices=["fp32", "fp64"], help="Training dtype."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Fine-tune epochs (default: 10 for LoRA, 50 for naive).",
    )
    parser.add_argument("--batch-size", type=int, default=4, help="mace_run_train batch size.")
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (default: 5e-3 for LoRA, 1e-3 for naive).",
    )
    parser.add_argument(
        "--lora",
        action="store_true",
        help="Parameter-efficient LoRA fine-tune (native mace_run_train --lora).",
    )
    parser.add_argument("--lora-rank", type=int, default=None, help="LoRA rank (default: 4).")
    parser.add_argument("--lora-alpha", type=float, default=None, help="LoRA alpha (default: 1.0).")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, required=True, help="Seed of every random stream.")
    parser.add_argument(
        "--validation-dataset",
        default=None,
        help="Validation partition for mace_run_train (replaces the random hold-out).",
    )
    parser.add_argument("--device", default=None, choices=["CUDA", "CPU", "cuda", "cpu"])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load the dataset but do not train / write a checkpoint.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    ckpt = finetune_mace(
        args.dataset,
        args.output_dir,
        elemental_reference_manifest=args.elemental_reference_manifest,
        family=args.family,
        base_model=args.base_model,
        model_id=args.model_id,
        precision=args.precision,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lora=args.lora,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
        run=not args.dry_run,
        validation_dataset=args.validation_dataset,
    )
    print(ckpt)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
