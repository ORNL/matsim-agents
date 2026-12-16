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

"""The ONLY HydraGNN fine-tune: keep pretrained branch-7 (OMat24) as the single head.

matsim-agents uses only HydraGNN branch-7 (OMat24). The other 15 heads are
discarded and pretrained branch-7 is re-keyed as ``branch-0`` on top of the
pretrained backbone, then trained. The head surgery reuses
``ORNL/HydraGNN_GFM_FineTuning4Materials`` (``utils/update_model.py``).

Strategies:

* ``unfrozen`` -- train backbone + branch-7 head.
* ``frozen``   -- freeze the message-passing backbone and train only the head.

The objective is per-atom energy MSE + force MSE (forces via ``autograd``);
with ``num_branches == 1`` HydraGNN's decoder uses ``branch-0`` directly.

Energy readouts (``readout``):

* ``graph``    -- branch-7's pretrained graph head, ``E = MLP(sum_i h_i)`` (not extensive).
* ``node_sum`` -- a new per-atom head on the branch-7 backbone, ``E = sum_i MLP(h_i)``,
  extensive by construction. It starts untrained, so pair it with enough data.

Activations (node-sum only): ``head_activation`` and ``backbone_activation`` are
``pretrained`` (the GFM's ReLU) or ``silu`` (a smooth energy surface; a SiLU backbone needs
the ``unfrozen`` strategy to re-adapt its weights). A resumed model keeps its own.

Magnetic moments (``magnetic_features``, a :func:`~matsim_agents.backends.mlip.
hydragnn_magnetic.magnetic_spec` record): per-atom DFT moments enter the backbone as
rotation- and time-reversal-invariant scalars (see
:mod:`~matsim_agents.backends.mlip.hydragnn_magnetic`). Every frame must carry its
``magmoms``. The new parameters train under both strategies; a resumed model keeps its own.

Energy labels (``energy_labels``):

* ``formation``   -- total-cell formation energies against a declared DFT elemental
  reference manifest (campaign data).
* ``pretraining`` -- a subset of a HydraGNN pretraining dataset on its own label,
  extracted by :mod:`~matsim_agents.backends.mlip.training.hydragnn_adios_subset`;
  each frame carries the charge/spin it was conditioned on.

Saved artifacts (in ``output_dir``):

* ``ft_model.pk``   -- the fine-tuned single-head checkpoint.
* ``config.json``   -- the **original** GFM (16-branch) config, so eval can
  rebuild the backbone and re-apply the head surgery for a byte-identical model.
* ``newhead.json``  -- the fine-tune head config (``ft_config`` for ``update_architecture``,
  ``node_head`` for the node-sum readout), the strategy, the graph settings and the
  charge/spin conditioning, consumed by the single-head calculator path.
* ``cost.json``     -- wall time / GPU-hours / peak memory / parameter counts.

Must run in the **hydragnn** venv (needs ``torch_scatter``/``hydragnn``).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from matsim_agents.backends.mlip.config import (
    HYDRAGNN_DATASET_HEADS,
    HYDRAGNN_INFERENCE_HEAD_INDEX,
    resolve_hydragnn_inference_head,
)
from matsim_agents.backends.mlip.devices import ACCELERATOR_TYPES, default_torch_device
from matsim_agents.backends.mlip.hydragnn_checkpoint import load_hydragnn_state_dict
from matsim_agents.backends.mlip.hydragnn_magnetic import (
    DEFAULT_HEAD_HIDDEN_DIM,
    DEFAULT_HIDDEN_DIM,
    DEFAULT_INDUCED_TOLERANCE,
    DEFAULT_MOMENT_SCALE,
    DEFAULT_NUM_RADIAL,
    DEFAULT_SIGN_THRESHOLD,
    MAGNETIC_FEATURES_KEY,
    check_induced_sources,
    check_magnetic_spec,
    check_training_moments,
    install_magnetic_conditioning,
    magnetic_spec,
    moment_head,
    predict_moment_parts,
    predicts_induced,
)
from matsim_agents.backends.mlip.hydragnn_newhead import (
    ACTIVATIONS,
    GRAPH_READOUT,
    NODE_SUM_READOUT,
    PRETRAINED_ACTIVATION,
    READOUTS,
    check_recorded_ft_repo,
    install_node_sum_head,
    keep_only_branch_7,
    load_update_model,
    newhead_activations,
    newhead_field,
    newhead_magnetic,
    newhead_readout,
    rebuild_single_head,
    set_backbone_activation,
    structure_energies,
    verify_ft_repo,
)
from matsim_agents.backends.mlip.hydragnn_source import (
    verify_hydragnn_source,
    write_hydragnn_source_record,
)
from matsim_agents.backends.mlip.training.cost import CostReport, count_parameters, track_cost
from matsim_agents.backends.mlip.training.hydragnn_data import (
    _atoms_to_data,
    _resolve_hydragnn_paths,
    _split,
    load_gfm_state_dict,
)
from matsim_agents.backends.mlip.training.train_loop import train_keep_best
from matsim_agents.core.energy_conventions import (
    FORMATION_ENERGY_REFERENCE,
    HYDRAGNN_PRETRAINING_LABEL,
)
from matsim_agents.core.hashing import sha256_file as _sha256_file
from matsim_agents.core.seeding import seed_process
from matsim_agents.core.source_provenance import (
    matsim_agents_source_record,
    write_matsim_agents_source_record,
)

log = logging.getLogger(__name__)

# Epoch checkpoint in the output dir; removed when the run completes.
TRAIN_CHECKPOINT = "train-checkpoint.pt"

STRATEGIES = ("unfrozen", "frozen")
ENERGY_LABELS = ("formation", "pretraining")
# Default hidden layers of a new node-sum head.
DEFAULT_NODE_HEAD_LAYERS = (128, 128)

# Map our user-facing strategy -> (load_pretrained, ORNL freeze_mode).
_STRATEGY_SPEC = {
    "unfrozen": (True, "none"),
    "frozen": (True, "message_passing"),
}

GFM_HEAD_DATASETS = HYDRAGNN_DATASET_HEADS


def _resolve_head_index(head=None) -> int:
    """Always 7 (OMat24); any other head raises."""
    return resolve_hydragnn_inference_head(head)


# --------------------------------------------------------------------------- #
# Fine-tune head config                                                        #
# --------------------------------------------------------------------------- #


def build_newhead_ft_config(
    gfm_cfg: dict,
    *,
    freeze_mode: str,
    head_arch: dict | None = None,
) -> dict:
    """Build the fine-tune config consumed by ORNL ``update_model``.

    A single ``branch-0`` graph head is created. By default its architecture
    matches the GFM's existing branch-0 head (self-consistent sizing); pass
    ``head_arch`` to override ``num_sharedlayers``/``dim_sharedlayers``/
    ``num_headlayers``/``dim_headlayers``.
    """
    arch = gfm_cfg["NeuralNetwork"]["Architecture"]
    base_branch = copy.deepcopy(arch["output_heads"]["graph"][0])
    branch0 = {"type": "branch-0", "architecture": head_arch or base_branch["architecture"]}
    return {
        "NeuralNetwork": {
            "Architecture": {
                "output_heads": {"graph": [branch0]},
                "output_dim": [1],
                "output_type": ["graph"],
                "task_weights": [1.0],
            },
            "Training": {"freeze_mode": freeze_mode, "keep_pretrained_decoder": False},
        }
    }


def apply_pretrained_head_surgery(
    model, branch_index: int, *, ft_repo=None, freeze_mode: str = "none"
):
    """Delete every pretrained branch except branch-7 (OMat24), kept as the single head.

    Requires the pretrained decoder to already be loaded into ``model``. Returns
    the updated model.
    """
    if branch_index != HYDRAGNN_INFERENCE_HEAD_INDEX:
        raise ValueError(f"HydraGNN head {branch_index} is forbidden; only branch-7 (OMat24)")
    model = keep_only_branch_7(model)
    if freeze_mode and freeze_mode != "none":
        model = load_update_model(ft_repo).apply_freeze_mode(
            model, {"NeuralNetwork": {"Training": {"freeze_mode": freeze_mode}}}
        )
    return model


def _resume_single_head_model(model, state_dict, newhead, *, ft_repo, freeze_mode):
    model = rebuild_single_head(model, newhead, ft_repo=ft_repo)
    load_hydragnn_state_dict(model, state_dict)
    if freeze_mode != "none":
        model = load_update_model(ft_repo).apply_freeze_mode(
            model, {"NeuralNetwork": {"Training": {"freeze_mode": freeze_mode}}}
        )
    return model


def _split_training_only(graphs, supplement_graphs, val_fraction, seed):
    """Random hold-out over the subset graphs; ``supplement_graphs`` join the train split only.

    Splitting after appending supplements would let ``supplement_repeat`` copies of one
    structure land in both splits and contaminate the validation loss that selects the best
    checkpoint.
    """
    train_graphs, val_graphs = _split(graphs, val_fraction, seed)
    return list(train_graphs) + list(supplement_graphs), val_graphs


def _frame_conditioning(frames, charge: float, spin: float, *, per_frame: bool):
    """The one ``(charge, spin)`` the frames were labelled with.

    Pretraining-label frames carry the ``graph_attr`` the model was conditioned on; they
    must agree, and the recorded value is used for inference too.
    """
    if not per_frame:
        return float(charge), float(spin)
    values = {
        (float(a.info["charge"]), float(a.info["spin"]))
        for a in frames
        if "charge" in a.info and "spin" in a.info
    }
    if len(values) != 1 or any("charge" not in a.info or "spin" not in a.info for a in frames):
        raise ValueError(
            "pretraining frames must all carry one charge/spin conditioning; "
            f"found {sorted(values)}"
        )
    return values.pop()


# --------------------------------------------------------------------------- #
# Training-label scales                                                       #
# --------------------------------------------------------------------------- #


def _target_scales(train_graphs) -> tuple[float, float]:
    """RMS force scale and per-atom formation-energy scale over the train split.

    Dividing the force and energy residuals by these scales makes the training
    loss ``O(1)`` regardless of the material. Without it the force term is
    ``force_weight * mean(F^2)`` (``~95 * ~19 ~ 1800`` for the Cantor HEA), which
    sits at the ``predict-zero-forces`` value and a gentle step cannot escape it,
    collapsing the new head into a constant predictor. Scales are floored so a
    single-composition or near-equilibrium split cannot amplify noise.
    """

    sq = 0.0
    n = 0
    peratom = []
    for g in train_graphs:
        f = g.forces.reshape(-1)
        sq += float((f.double() ** 2).sum())
        n += f.numel()
        na = int(g.atomic_numbers.numel())
        peratom.append(float(g.energy.item()) / max(na, 1))
    f_scale = (sq / max(n, 1)) ** 0.5
    f_scale = f_scale if f_scale > 1e-6 else 1.0
    e_scale = float(np.std(peratom)) if len(peratom) > 1 else 0.0
    e_scale = max(e_scale, 1e-2)  # eV/atom floor
    return f_scale, e_scale


# --------------------------------------------------------------------------- #
# Single-branch MLIP loss                                                      #
# --------------------------------------------------------------------------- #


def _stress_scale(train_graphs) -> float | None:
    """RMS of the stress labels (eV/A^3) over the train split; ``None`` without any.

    Floored at 1e-3 eV/A^3 (0.16 GPa) so near-zero-stress datasets cannot amplify noise.
    """
    import torch

    labelled = [g.stress for g in train_graphs if bool(g.stress_mask.item())]
    if not labelled:
        return None
    rms = float(torch.cat(labelled).double().pow(2).mean().sqrt())
    return max(rms, 1e-3)


def _deviatoric(stress):
    """Traceless part of ``(..., 3, 3)`` stress tensors: the shear the pressure hides."""
    import torch

    trace = stress.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] / 3.0
    return stress - trace * torch.eye(3, dtype=stress.dtype, device=stress.device)


def _shear_stress_scale(train_graphs) -> float | None:
    """RMS of the deviatoric stress labels (eV/A^3) over the train split; ``None`` without any.

    The full stress RMS is set by the pressure (an order of magnitude larger in these datasets),
    so a separately scaled shear term keeps C' and C44 errors visible to the optimizer.
    Floored like :func:`_stress_scale`.
    """
    import torch

    labelled = [g.stress for g in train_graphs if bool(g.stress_mask.item())]
    if not labelled:
        return None
    rms = float(_deviatoric(torch.cat(labelled).double()).pow(2).mean().sqrt())
    return max(rms, 1e-3)


def _apply_batched_virtual_strain(batch):
    """Per-graph zero strain leaf ``(B, 3, 3)`` applied to positions and edge shifts.

    The batched form of :func:`matsim_agents.backends.mlip.calculator._apply_virtual_strain`:
    atom ``i`` and edge ``e`` move with the deformation of their own graph, so
    ``dE_b/d eps_b`` is graph ``b``'s virial.
    """
    import torch

    num_graphs = int(batch.num_graphs)
    dtype, device = batch.pos.dtype, batch.pos.device
    strain = torch.zeros((num_graphs, 3, 3), dtype=dtype, device=device, requires_grad=True)
    deform = torch.eye(3, dtype=dtype, device=device) + 0.5 * (strain + strain.transpose(1, 2))
    pos = batch.pos
    batch.pos = torch.einsum("ni,nij->nj", pos, deform[batch.batch])
    edge_graph = batch.batch[batch.edge_index[0]]
    batch.edge_shifts = torch.einsum("ei,eij->ej", batch.edge_shifts.to(dtype), deform[edge_graph])
    return pos, strain


def _batch_loss_single_head(
    model,
    batch,
    e_w,
    f_w,
    *,
    f_scale=1.0,
    e_scale=1.0,
    s_w=0.0,
    s_scale=1.0,
    autocast_dtype=None,
    readout=GRAPH_READOUT,
    m_w=0.0,
    terms=None,
    sd_w=0.0,
    sd_scale=1.0,
    predicted_moments=False,
):
    from matsim_agents.backends.mlip.hydragnn_precision import hydragnn_autocast

    with hydragnn_autocast(batch.pos.device, autocast_dtype):
        return _batch_loss_single_head_impl(
            model,
            batch,
            e_w,
            f_w,
            f_scale=f_scale,
            e_scale=e_scale,
            s_w=s_w,
            s_scale=s_scale,
            readout=readout,
            m_w=m_w,
            terms=terms,
            sd_w=sd_w,
            sd_scale=sd_scale,
            predicted_moments=predicted_moments,
        )


def _batch_loss_single_head_impl(
    model,
    batch,
    e_w,
    f_w,
    *,
    f_scale=1.0,
    e_scale=1.0,
    s_w=0.0,
    s_scale=1.0,
    readout=GRAPH_READOUT,
    m_w=0.0,
    terms=None,
    sd_w=0.0,
    sd_scale=1.0,
    predicted_moments=False,
):
    """Energy (per-atom) + force MSE, plus stress MSE when ``s_w > 0``, for the ``branch-0`` head.

    ``m_w > 0`` (a moment-size model) adds the MSE (muB^2) of the predicted moment sizes on
    the sites with a direction, from a first pass at ``batch.moment_direction``; the energy
    pass then runs at the DFT sizes along those directions (``batch.magmom``). With induced
    moments the other sites' squared vector errors against ``batch.moment_induced`` join the
    same mean, and ``batch.magmom`` holds every site's DFT moment.

    ``f_scale``/``e_scale``/``s_scale`` normalise the residuals to ``O(1)`` so the objective
    is well-conditioned and balanced (see :func:`_target_scales`); with the
    scales at ``1.0`` this reduces to the raw eV / eV-per-atom loss. The stress is
    ``(1/V) dE/d eps`` of a per-graph virtual strain (the calculator's definition), taken
    only over graphs whose ``stress_mask`` is set. ``sd_w > 0`` adds the MSE of its deviatoric
    (traceless) part, scaled by ``sd_scale``: the shear that sets C' and C44.
    ``predicted_moments`` runs the energy pass at the predicted moments (size times direction, plus
    the induced moments) instead of the DFT ones, as inference does; the moment loss is unchanged.

    ``terms`` (a dict) receives each term as ``(sum, count)`` of its normalised squared errors
    over the values it averages: ``energy`` per graph, ``forces`` and ``stress`` per labelled
    component, ``moments`` per supervised site.
    """
    import torch
    import torch.nn.functional as F

    num_graphs = int(batch.num_graphs)
    batch.pos.requires_grad_(True)
    node_counts = torch.bincount(batch.batch, minlength=num_graphs)
    use_stress = (s_w > 0 or sd_w > 0) and bool(batch.stress_mask.any())
    if use_stress:
        pos, strain = _apply_batched_virtual_strain(batch)
        inputs = (pos, strain)
    else:
        inputs = (batch.pos,)

    m_loss = None
    if m_w > 0:
        trained_moments = batch.magmom
        batch.magmom = batch.moment_direction
        sizes, induced = predict_moment_parts(model, batch)
        batch.magmom = trained_moments
        on = torch.linalg.norm(batch.moment_direction, dim=-1) > 0
        # Per-site squared errors (muB^2): sizes where a direction is imposed and, with
        # induced moments, the moment vectors of every other site.
        errors = [(sizes[on] - batch.moment_size[on].to(sizes.dtype)) ** 2]
        if induced is not None:
            target = batch.moment_induced.to(induced.dtype)
            errors.append(((induced[~on] - target[~on]) ** 2).sum(-1))
        errors = torch.cat(errors)
        if errors.numel():
            m_loss = errors.mean()
        if predicted_moments:
            batch.magmom = (
                sizes.unsqueeze(-1).to(batch.moment_direction.dtype) * batch.moment_direction
            )
            if induced is not None:
                batch.magmom = batch.magmom + induced.to(batch.magmom.dtype)

    pred = model(batch)
    energy = structure_energies(pred, batch.batch, num_graphs, readout)

    grads = torch.autograd.grad(
        energy,
        inputs,
        grad_outputs=torch.ones_like(energy),
        create_graph=True,
    )
    forces_pred = -grads[0]

    # Labels already contain total-cell formation energies; normalize only.
    e_target = batch.energy.view(num_graphs)
    e_loss = F.mse_loss((energy / node_counts) / e_scale, (e_target / node_counts) / e_scale)
    f_loss = F.mse_loss(forces_pred / f_scale, batch.forces / f_scale)
    loss = e_w * e_loss + f_w * f_loss
    if terms is not None:
        terms["energy"] = (float(e_loss.detach()) * num_graphs, num_graphs)
        terms["forces"] = (float(f_loss.detach()) * forces_pred.numel(), forces_pred.numel())
    if use_stress:
        cells = batch.cell.view(num_graphs, 3, 3).to(grads[1].dtype)
        volume = torch.linalg.det(cells).abs().view(num_graphs, 1, 1)
        mask = batch.stress_mask.view(num_graphs)
        # Unlabelled (non-periodic) frames have a zero cell: dividing by their volume gives 0/0 and
        # a NaN gradient even though the loss selects them out, so give them a unit volume.
        volume = torch.where(mask.view(-1, 1, 1), volume, torch.ones_like(volume))
        stress_pred = grads[1] / volume
        target = batch.stress.view(num_graphs, 3, 3)
        n = stress_pred[mask].numel()
        if s_w > 0:
            s_loss = F.mse_loss(stress_pred[mask] / s_scale, target[mask] / s_scale)
            loss = loss + s_w * s_loss
            if terms is not None:
                terms["stress"] = (float(s_loss.detach()) * n, n)
        if sd_w > 0:
            sd_loss = F.mse_loss(
                _deviatoric(stress_pred[mask]) / sd_scale, _deviatoric(target[mask]) / sd_scale
            )
            loss = loss + sd_w * sd_loss
            if terms is not None:
                terms["shear_stress"] = (float(sd_loss.detach()) * n, n)
    if m_loss is not None:
        loss = loss + m_w * m_loss
        if terms is not None:
            terms["moments"] = (float(m_loss.detach()) * errors.numel(), errors.numel())
    return loss


@dataclass(frozen=True)
class _LossSpec:
    """Loss weights, normalisation scales, and autocast dtype for one fine-tune run."""

    e_w: float
    f_w: float
    f_scale: float
    e_scale: float
    autocast_dtype: Any
    readout: str = GRAPH_READOUT
    s_w: float = 0.0
    s_scale: float = 1.0
    m_w: float = 0.0
    sd_w: float = 0.0
    sd_scale: float = 1.0
    predicted_moments: bool = False
    last_terms: dict = field(default_factory=dict, compare=False)

    def checkpoint_record(self) -> dict:
        """Every setting of the objective, for the resume key: another objective is another run."""
        from dataclasses import fields

        return {
            f.name: str(getattr(self, f.name))
            if f.name == "autocast_dtype"
            else getattr(self, f.name)
            for f in fields(self)
            if f.compare
        }

    def __call__(self, model, batch):
        self.last_terms.clear()
        return _batch_loss_single_head(
            model,
            batch,
            self.e_w,
            self.f_w,
            f_scale=self.f_scale,
            e_scale=self.e_scale,
            s_w=self.s_w,
            s_scale=self.s_scale,
            autocast_dtype=self.autocast_dtype,
            readout=self.readout,
            m_w=self.m_w,
            terms=self.last_terms,
            sd_w=self.sd_w,
            sd_scale=self.sd_scale,
            predicted_moments=self.predicted_moments,
        )

    def describe_terms(self, sums: dict) -> str:
        """Normalised MSE and physical RMSE of each ``(sum, count)`` term (see ``terms``)."""
        from ase.units import GPa

        units = {
            "energy": (self.e_scale * 1e3, "meV/atom"),
            "forces": (self.f_scale, "eV/A"),
            "stress": (self.s_scale / GPa, "GPa"),
            "shear_stress": (self.sd_scale / GPa, "GPa"),
            "moments": (1.0, "muB"),
        }
        parts = []
        for key, (total, count) in sums.items():
            value = total / max(count, 1)
            scale, unit = units[key]
            rmse = math.sqrt(max(value, 0.0)) * scale
            parts.append(f"{key}={value:.4g} (rmse {rmse:.4g} {unit})")
        return " ".join(parts)


# --------------------------------------------------------------------------- #
# Fine-tune stages                                                            #
# --------------------------------------------------------------------------- #


def _finetune_protocol(
    strategy: str,
    head_index: int | None,
    freeze_mode: str,
    *,
    readout: str,
    resumed_from: Path | None,
) -> dict:
    """Provenance of the fine-tune. The backbone always comes from ``head_index``; the energy
    head is the retained pretrained decoder for ``graph`` and a newly initialized MLP for
    ``node_sum`` (``install_node_sum_head`` drops the pretrained decoder)."""
    if readout not in READOUTS:
        raise ValueError(f"readout must be one of {READOUTS}; got {readout!r}")
    origin = [GFM_HEAD_DATASETS[head_index]] if head_index is not None else []
    if resumed_from is not None:
        head_init = "resumed"
    else:
        head_init = "new" if readout == NODE_SUM_READOUT else "pretrained"
    protocol = {
        "backend": "hydragnn",
        "protocol": f"newhead-finetune-{strategy}",
        "energy_readout": readout,
        "backbone_from": origin,
        "head_init": head_init,
        "pretrained_heads": origin if readout == GRAPH_READOUT else [],
        "freeze_mode": freeze_mode,
    }
    if resumed_from is not None:
        protocol["resumed_from"] = str(resumed_from)
    return protocol


def _load_resume_metadata(
    gfm_logdir: Path,
    gfm_checkpoint: str | None,
    *,
    head_arch: dict | None,
    head_index: int | None,
) -> tuple[dict, str | None, int]:
    """Verify a previous single-head run and return its metadata, checkpoint, and head."""
    from ase.calculators.calculator import Calculator

    from matsim_agents.backends.mlip.hydragnn_energy import restore_hydragnn_total_energy

    restore_hydragnn_total_energy(Calculator(), gfm_logdir, gfm_checkpoint)
    previous = json.loads((gfm_logdir / "energy-convention.json").read_text())
    gfm_checkpoint = gfm_checkpoint or previous["checkpoint"]
    resume_metadata = json.loads((gfm_logdir / "newhead.json").read_text())
    if resume_metadata.get("head_index") != head_index:
        raise ValueError(
            f"Cannot resume {gfm_logdir}: head_index={resume_metadata.get('head_index')!r}; "
            "only models fine-tuned from branch-7 (OMat24) are allowed"
        )
    if head_arch is not None:
        raise ValueError("Resuming a single-head checkpoint cannot replace its head architecture")
    return resume_metadata, gfm_checkpoint, resume_metadata["head_index"]


def _loss_weights(
    arch: dict, normalize: bool, energy_weight: float | None, force_weight: float | None
) -> tuple[float, float]:
    # With the normalised loss the residuals are already O(1), so forces and
    # energy are balanced at unit weight; the raw config force_weight (~95) is
    # only appropriate for the un-normalised eV^2 objective.
    _w_default = 1.0 if normalize else arch.get("force_weight", 1.0)
    e_w = float(
        energy_weight
        if energy_weight is not None
        else (1.0 if normalize else arch.get("energy_weight", 1.0))
    )
    f_w = float(force_weight if force_weight is not None else _w_default)
    return e_w, f_w


def _build_single_head_model(
    hcfg: dict,
    *,
    param_dtype: Any,
    dev: Any,
    load_pretrained: bool,
    gfm_logdir: Path,
    gfm_checkpoint: str | None,
    resume_metadata: dict | None,
    freeze_mode: str,
    head_arch: dict | None,
    head_index: int | None,
    ft_repo: str | Path | None,
    readout: str = GRAPH_READOUT,
    node_head_layers: list[int] | None = None,
    head_activation: str = PRETRAINED_ACTIVATION,
    backbone_activation: str = PRETRAINED_ACTIVATION,
    magnetic: dict | None = None,
) -> tuple[Any, dict]:
    """Build the GFM, load its backbone, and reduce the decoder to one ``branch-0`` head."""
    import torch
    from hydragnn.models.create import create_model_config

    model = create_model_config(config=hcfg["NeuralNetwork"], verbosity=0)
    torch.set_default_dtype(param_dtype)
    model = model.to(dtype=param_dtype, device=dev)
    if not load_pretrained:
        raise ValueError("HydraGNN fine-tuning must start from pretrained branch-7 (OMat24)")
    ckpt_path, state_dict = load_gfm_state_dict(gfm_logdir, gfm_checkpoint, dev)
    if resume_metadata is None:
        load_hydragnn_state_dict(model, state_dict, strict=False)
    log.info("Loaded pretrained backbone from %s", ckpt_path.name)

    # The recorded ``ft_config`` always describes a single branch-0 head with the
    # GFM's head architecture, so the eval/calculator path rebuilds a matching
    # shape and loads the fine-tuned checkpoint over it regardless of how the
    # head was initialised here.
    ft_config = build_newhead_ft_config(hcfg, freeze_mode=freeze_mode, head_arch=head_arch)
    if resume_metadata is not None:
        ft_config = resume_metadata["ft_config"]
        model = _resume_single_head_model(
            model, state_dict, resume_metadata, ft_repo=ft_repo, freeze_mode=freeze_mode
        )
        log.info("Resumed fine-tuned backbone and single head without reinitializing readout")
    else:
        model = apply_pretrained_head_surgery(
            model, head_index, ft_repo=ft_repo, freeze_mode=freeze_mode
        )
        log.info(
            "Kept pretrained head branch-%d (%s) as branch-0",
            head_index,
            GFM_HEAD_DATASETS[head_index],
        )
        if readout == NODE_SUM_READOUT:
            # A frozen backbone stays frozen: the new head's parameters are the only
            # trainable ones under ``message_passing`` freezing.
            model = install_node_sum_head(model, node_head_layers, head_activation)
            model = set_backbone_activation(model, backbone_activation)
            log.info(
                "Replaced the graph head with a per-atom node-sum head %s "
                "(head activation %s, backbone activation %s)",
                node_head_layers,
                head_activation,
                backbone_activation,
            )
        # After any freezing, so the moment inputs train with a frozen backbone too.
        model = install_magnetic_conditioning(
            model, magnetic, radius=float(hcfg["NeuralNetwork"]["Architecture"]["radius"])
        )
        if magnetic is not None:
            log.info("Added magnetic-moment node inputs %s", magnetic)
    # update_architecture builds new Linear layers with the default dtype; make
    # sure the whole model (backbone + new head) is on the training precision.
    torch.set_default_dtype(param_dtype)
    model = model.to(dtype=param_dtype, device=dev)
    return model, ft_config


def _warmup_cosine_scheduler(optimizer, steps_per_epoch: int, epochs: int, warmup_frac: float):
    """Linear warmup then cosine decay over the full training run.

    A schedule (plus gradient clipping) lets us use a larger effective step
    without the constant-predictor collapse that a flat high LR caused.
    """
    import math

    import torch

    steps_per_epoch = max(steps_per_epoch, 1)
    total_steps = max(steps_per_epoch * int(epochs), 1)
    warmup_steps = max(int(total_steps * float(warmup_frac)), 1)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


class _WarmupThenPlateau:
    """Linear per-batch warmup over ``warmup_steps``, then ReduceLROnPlateau on validation."""

    def __init__(self, optimizer, warmup_steps: int, plateau):
        self.optimizer = optimizer
        self.warmup_steps = max(int(warmup_steps), 0)
        self.plateau = plateau
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.steps = 0
        self._set_warmup_lr()

    def _set_warmup_lr(self) -> None:
        if self.steps < self.warmup_steps:
            f = (self.steps + 1) / self.warmup_steps
            for g, lr in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
                g["lr"] = lr * f

    def batch_step(self) -> None:
        self.steps += 1
        if self.steps < self.warmup_steps:
            self._set_warmup_lr()
        elif self.steps == self.warmup_steps:
            for g, lr in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
                g["lr"] = lr

    def step(self, metric) -> None:
        if self.steps >= self.warmup_steps:
            self.plateau.step(metric)

    def state_dict(self) -> dict:
        return {
            "steps": self.steps,
            "base_lrs": self.base_lrs,
            "plateau": self.plateau.state_dict(),
        }

    def load_state_dict(self, state: dict) -> None:
        self.steps = state["steps"]
        self.base_lrs = state["base_lrs"]
        self.plateau.load_state_dict(state["plateau"])


def _save_single_head_logdir(
    model,
    output_dir: Path,
    *,
    config_path: Path,
    checkpoint_name: str,
    metadata: dict,
    source_record: dict,
    code_record: dict,
) -> Path:
    """Write the checkpoint, the ORIGINAL GFM config, and ``newhead.json``."""
    import torch

    ckpt_out = output_dir / checkpoint_name
    torch.save({"model_state_dict": model.state_dict()}, ckpt_out)
    # The original GFM config lets eval rebuild the backbone and re-apply surgery.
    shutil.copyfile(config_path, output_dir / "config.json")
    (output_dir / "newhead.json").write_text(json.dumps(metadata, indent=2))
    write_hydragnn_source_record(output_dir, source_record)
    write_matsim_agents_source_record(output_dir, code_record)
    return ckpt_out


# --------------------------------------------------------------------------- #
# Public entry point                                                          #
# --------------------------------------------------------------------------- #


def _check_magnetic_training(
    magnetic_features: dict | None, energy_labels: str, moment_size_weight: float
) -> None:
    """Refuse magnetic inputs on moment-free labels and a moment-size head without size loss."""
    if magnetic_features is not None and energy_labels == "pretraining":
        raise ValueError(
            "pretraining subsets carry no per-atom moments; magnetic features need DFT magmoms"
        )
    if moment_head(magnetic_features) is not None and not (
        moment_size_weight > 0 and math.isfinite(moment_size_weight)
    ):
        raise ValueError(
            f"a moment-size head needs moment_size_weight > 0; got {moment_size_weight}"
        )


def finetune_hydragnn_newhead(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    gfm_logdir: str | Path,
    strategy: str = "unfrozen",
    head: str | int = "OMat24",
    gfm_checkpoint: str | None = None,
    head_arch: dict | None = None,
    epochs: int = 20,
    lr: float = 1e-4,
    batch_size: int = 4,
    val_fraction: float = 0.1,
    seed: int,
    energy_weight: float | None = None,
    force_weight: float | None = None,
    stress_weight: float = 0.0,
    shear_stress_weight: float = 0.0,
    normalize: bool = True,
    grad_clip: float = 10.0,
    warmup_frac: float = 0.05,
    charge: float = 0.0,
    spin: float = 0.0,
    hydragnn_root: str | Path | None = None,
    ft_repo: str | Path | None = None,
    device: str | None = None,
    checkpoint_name: str = "ft_model.pk",
    run: bool = True,
    elemental_reference_manifest: str | Path | None = None,
    validation_dataset: str | Path | None = None,
    readout: str | None = None,
    node_head_layers: list[int] | None = None,
    energy_labels: str = "formation",
    max_neighbours: int | None = None,
    head_activation: str | None = None,
    backbone_activation: str | None = None,
    magnetic_features: dict | None = None,
    magnetic_induced_tolerance: float = DEFAULT_INDUCED_TOLERANCE,
    moment_size_weight: float = 1.0,
    train_at_predicted_moments: bool = False,
    supplement_datasets: list[str | Path] | None = None,
    supplement_offsets: str | Path | None = None,
    supplement_repeat: int = 1,
    early_stopping_patience: int | None = 12,
    early_stopping_min_delta: float = 1e-4,
    plateau_factor: float = 0.5,
    plateau_patience: int = 4,
) -> Path:
    """Keep pretrained branch-7 (OMat24) as the single head and fine-tune it.

    ``strategy`` is ``"unfrozen"`` or ``"frozen"``; ``head`` must be branch-7.
    ``readout`` is ``"graph"`` (default) or ``"node_sum"``; a resumed model keeps its own.
    ``energy_labels`` is ``"formation"`` (needs ``elemental_reference_manifest``) or
    ``"pretraining"`` (a dataset from ``hydragnn_adios_subset``; per-frame charge/spin).
    ``max_neighbours`` overrides the GFM config's neighbour cap for the training graphs
    and is recorded for inference. ``head_activation``/``backbone_activation`` (node-sum
    only) are ``"pretrained"`` (default) or ``"silu"``. ``magnetic_features`` (a
    ``magnetic_spec`` record) adds the frames' DFT moments as node inputs; a frame with a
    moment above ``magnetic_induced_tolerance`` (muB) on an element outside its
    ``magnetizable_elements`` is refused. A record with a ``moment_head`` trains the
    moment sizes too, weighted by ``moment_size_weight`` (> 0) per muB^2
    (:mod:`~matsim_agents.backends.mlip.hydragnn_magnetic`).
    ``supplement_datasets`` (pretraining labels only) adds labelled extxyz frames from
    another DFT code to the training split, converted with the per-element
    ``supplement_offsets`` record (:mod:`.hydragnn_supplement`) and repeated
    ``supplement_repeat`` times.
    Returns the output logdir (``config.json`` + ``newhead.json`` +
    ``checkpoint_name``). With ``run=False`` only one forward/loss step runs.
    """
    if early_stopping_patience is not None and early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be positive or None")
    if not 0 <= warmup_frac < 1:
        raise ValueError("warmup_frac must be in [0, 1)")
    if early_stopping_min_delta < 0:
        raise ValueError("early_stopping_min_delta must be non-negative")
    if not 0 < plateau_factor < 1:
        raise ValueError("plateau_factor must be between 0 and 1")
    if plateau_patience < 0:
        raise ValueError("plateau_patience must be non-negative")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}; got {strategy!r}")
    if energy_labels not in ENERGY_LABELS:
        raise ValueError(f"energy_labels must be one of {ENERGY_LABELS}; got {energy_labels!r}")
    if readout is not None and readout not in READOUTS:
        raise ValueError(f"readout must be one of {READOUTS}; got {readout!r}")
    for name, value in (
        ("head_activation", head_activation),
        ("backbone_activation", backbone_activation),
    ):
        if value is not None and value not in ACTIVATIONS:
            raise ValueError(f"{name} must be one of {ACTIVATIONS}; got {value!r}")
    magnetic_features = check_magnetic_spec(magnetic_features)
    _check_magnetic_training(magnetic_features, energy_labels, moment_size_weight)
    code_record = matsim_agents_source_record()  # the code that trains, before any work
    load_pretrained, freeze_mode = _STRATEGY_SPEC[strategy]
    head_index = _resolve_head_index(head)

    from matsim_agents.backends.mlip.hydragnn_energy import save_pretraining_label_convention
    from matsim_agents.backends.mlip.training.hydragnn_adios_subset import (
        SUBSET_MANIFEST,
        load_subset_split,
    )
    from matsim_agents.data.formation_training import (
        prepare_hydragnn_training_frames,
        prepare_hydragnn_validation_frames,
        save_hydragnn_energy_convention,
    )

    seed_process(seed, "training")
    output_dir = Path(output_dir).expanduser().resolve()
    subset_manifest_path = None
    if energy_labels == "pretraining":
        if elemental_reference_manifest is not None:
            raise ValueError("pretraining labels use the dataset's own linear fit, not a manifest")
        frames, subset_manifest = load_subset_split(dataset_path)
        subset_manifest_path = Path(dataset_path).expanduser().resolve().parent / SUBSET_MANIFEST
        validation_frames = None
        if validation_dataset is not None:
            validation_frames, val_manifest = load_subset_split(validation_dataset)
            if val_manifest != subset_manifest:
                raise ValueError("training and validation splits come from different subsets")
    else:
        frames = prepare_hydragnn_training_frames(
            dataset_path, output_dir, elemental_reference_manifest
        )
        # A dataset split's validation partition replaces the random hold-out.
        validation_frames = (
            prepare_hydragnn_validation_frames(
                validation_dataset, output_dir, elemental_reference_manifest
            )
            if validation_dataset is not None
            else None
        )
    conditioning = _frame_conditioning(
        frames + list(validation_frames or []),
        charge,
        spin,
        per_frame=energy_labels == "pretraining",
    )
    charge, spin = conditioning
    supplement_record = None
    # Kept apart from ``frames``: supplement frames (and their repeats) are training-only and
    # never enter the random validation hold-out.
    extra_frames = []
    if supplement_datasets:
        if energy_labels != "pretraining" or supplement_offsets is None:
            raise ValueError("supplement datasets need pretraining labels and an offsets record")
        from matsim_agents.backends.mlip.training.hydragnn_supplement import (
            load_offsets,
            load_supplement_frames,
        )
        from matsim_agents.core.hashing import sha256_file

        offsets = load_offsets(supplement_offsets)
        extra_frames = load_supplement_frames(
            supplement_datasets,
            offsets,
            subset_manifest["linear_fit_eV_per_atom"],
            conditioning,
            repeat=supplement_repeat,
        )
        supplement_record = {
            "datasets": [
                {"path": str(Path(p).resolve()), "sha256": sha256_file(p)}
                for p in supplement_datasets
            ],
            "offsets": offsets,
            "offsets_sha256": sha256_file(supplement_offsets),
            "repeat": int(supplement_repeat),
            "n_frames": len(extra_frames) // int(supplement_repeat),
        }
        log.info(
            "Supplement: %d frames x%d from %s",
            supplement_record["n_frames"],
            supplement_repeat,
            [str(p) for p in supplement_datasets],
        )
    elif supplement_offsets is not None:
        raise ValueError("supplement_offsets given without supplement_datasets")
    root, example_dir = _resolve_hydragnn_paths(hydragnn_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    gfm_logdir = Path(gfm_logdir).expanduser().resolve()
    ft_record = verify_ft_repo(ft_repo)
    check_recorded_ft_repo(gfm_logdir, ft_record)
    source_record = {**verify_hydragnn_source(gfm_logdir), "ft_repo": ft_record}
    resume_metadata = None
    if (gfm_logdir / "newhead.json").exists():
        resume_metadata, gfm_checkpoint, head_index = _load_resume_metadata(
            gfm_logdir, gfm_checkpoint, head_arch=head_arch, head_index=head_index
        )
        resumed_readout = newhead_readout(resume_metadata)
        if readout is not None and readout != resumed_readout:
            raise ValueError(
                f"{gfm_logdir} has a {resumed_readout!r} readout; cannot resume as {readout!r}"
            )
        readout = resumed_readout
        if readout == NODE_SUM_READOUT:
            node_head_layers = resume_metadata["node_head"]["dim_headlayers"]
        if max_neighbours is None:
            max_neighbours = newhead_field(resume_metadata, "max_neighbours")
        # The resumed weights were trained with these activations; keep them.
        resumed_acts = newhead_activations(resume_metadata)
        for name, given, kept in zip(
            ("head_activation", "backbone_activation"),
            (head_activation, backbone_activation),
            resumed_acts,
            strict=True,
        ):
            if given is not None and given != kept:
                raise ValueError(f"{gfm_logdir} has {name} {kept!r}; cannot resume as {given!r}")
        head_activation, backbone_activation = resumed_acts
        # The resumed weights include (or lack) moment inputs; keep them as recorded.
        resumed_magnetic = newhead_magnetic(resume_metadata)
        if magnetic_features is not None and magnetic_features != resumed_magnetic:
            raise ValueError(
                f"{gfm_logdir} has magnetic_features {resumed_magnetic!r}; "
                f"cannot resume as {magnetic_features!r}"
            )
        magnetic_features = resumed_magnetic
        # The resumed record may add a moment-size head the arguments did not name.
        _check_magnetic_training(magnetic_features, energy_labels, moment_size_weight)
    readout = readout or GRAPH_READOUT
    if readout == NODE_SUM_READOUT:
        node_head_layers = [int(d) for d in (node_head_layers or DEFAULT_NODE_HEAD_LAYERS)]
    elif node_head_layers is not None:
        raise ValueError("node_head_layers applies only to the node_sum readout")
    head_activation = head_activation or PRETRAINED_ACTIVATION
    backbone_activation = backbone_activation or PRETRAINED_ACTIVATION
    if readout != NODE_SUM_READOUT and (head_activation, backbone_activation) != (
        PRETRAINED_ACTIVATION,
        PRETRAINED_ACTIVATION,
    ):
        raise ValueError("head_activation/backbone_activation apply only to the node_sum readout")

    import torch
    from hydragnn.preprocess.graph_samples_checks_and_updates import get_radius_graph_pbc
    from hydragnn.train.train_validate_test import resolve_precision
    from torch_geometric.loader import DataLoader

    # --- config + precision ---
    config_path = gfm_logdir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"GFM config.json not found in {gfm_logdir}")
    with open(config_path) as fh:
        hcfg = json.load(fh)
    arch = hcfg["NeuralNetwork"]["Architecture"]
    precision_str = hcfg["NeuralNetwork"]["Training"].get("precision", "fp32")
    _, param_dtype, autocast_dtype = resolve_precision(precision_str)
    torch.set_default_dtype(param_dtype)

    dev = torch.device(device or default_torch_device())
    radius = float(arch["radius"])
    max_neighbours = int(max_neighbours if max_neighbours is not None else arch["max_neighbours"])
    e_w, f_w = _loss_weights(arch, normalize, energy_weight, force_weight)

    # --- read dataset ---
    if not frames:
        raise ValueError(f"No frames read from {dataset_path}")

    model, ft_config = _build_single_head_model(
        hcfg,
        param_dtype=param_dtype,
        dev=dev,
        load_pretrained=load_pretrained,
        gfm_logdir=gfm_logdir,
        gfm_checkpoint=gfm_checkpoint,
        resume_metadata=resume_metadata,
        freeze_mode=freeze_mode,
        head_arch=head_arch,
        head_index=head_index,
        ft_repo=ft_repo,
        readout=readout,
        node_head_layers=node_head_layers,
        head_activation=head_activation,
        backbone_activation=backbone_activation,
        magnetic=magnetic_features,
    )
    # When the backbone is trainable (unfrozen) it must run in train()
    # mode so its norm layers update; a frozen backbone stays in eval() to keep
    # its pretrained running stats fixed. Running a trainable backbone in eval()
    # was a key reason the new-head fine-tune failed to move off zero-shot.
    backbone_trainable = freeze_mode == "none"
    model.train() if backbone_trainable else model.eval()

    trainable_params, total_params = count_parameters(model)
    log.info(
        "New-head fine-tune [%s]: num_branches=%d, %d / %d params trainable (%.3f%%)",
        strategy,
        int(getattr(model, "num_branches", 1)),
        trainable_params,
        total_params,
        100.0 * trainable_params / max(total_params, 1),
    )

    # --- build graphs ---
    add_edges_pbc = get_radius_graph_pbc(radius=radius, max_neighbours=max_neighbours)
    magnetic = magnetic_features is not None
    moment_spec = magnetic_features if moment_head(magnetic_features) is not None else None
    # With induced moments every site's DFT moment is a target, so no element is refused;
    # a frame with moments but no directed site is, as the head would predict zero there.
    if magnetic:
        if predicts_induced(magnetic_features):
            check = check_induced_sources
        else:
            check = check_training_moments
        check(
            [*frames, *extra_frames, *(validation_frames or [])],
            magnetic_features,
            magnetic_induced_tolerance,
        )
    graphs = [
        _atoms_to_data(
            a, add_edges_pbc, param_dtype, charge, spin, magnetic=magnetic, moment_spec=moment_spec
        )
        for a in frames
    ]
    graphs = [g for g in graphs if g is not None]
    supplement_graphs = [
        g
        for g in (
            _atoms_to_data(
                a,
                add_edges_pbc,
                param_dtype,
                charge,
                spin,
                magnetic=magnetic,
                moment_spec=moment_spec,
            )
            for a in extra_frames
        )
        if g is not None
    ]
    if len(graphs) + len(supplement_graphs) < 2:
        raise ValueError(
            f"Only {len(graphs) + len(supplement_graphs)} usable frames "
            "(need >=2 with energy+forces)."
        )
    if validation_frames is not None:
        train_graphs = graphs + supplement_graphs
        val_graphs = [
            g
            for g in (
                _atoms_to_data(
                    a,
                    add_edges_pbc,
                    param_dtype,
                    charge,
                    spin,
                    magnetic=magnetic,
                    moment_spec=moment_spec,
                )
                for a in validation_frames
            )
            if g is not None
        ]
    else:
        train_graphs, val_graphs = _split_training_only(
            graphs, supplement_graphs, val_fraction, seed
        )
    log.info("Graphs: %d train / %d val", len(train_graphs), len(val_graphs))

    # Force/energy normalisation scales (train split only); 1.0 disables it.
    if normalize:
        f_scale, e_scale = _target_scales(train_graphs)
    else:
        f_scale, e_scale = 1.0, 1.0
    s_w = float(stress_weight)
    m_w = float(moment_size_weight) if moment_spec is not None else 0.0
    sd_w = float(shear_stress_weight)
    if s_w < 0:
        raise ValueError(f"stress_weight must be >= 0; got {s_w}")
    if sd_w < 0:
        raise ValueError(f"shear_stress_weight must be >= 0; got {sd_w}")
    s_scale = sd_scale = 1.0
    n_stress = sum(bool(g.stress_mask.item()) for g in train_graphs)
    if s_w > 0 or sd_w > 0:
        if n_stress == 0:
            raise ValueError("a stress weight > 0 but no training frame carries a stress label")
        if normalize:
            s_scale = _stress_scale(train_graphs)
            sd_scale = _shear_stress_scale(train_graphs)
    log.info(
        "Stress: %d/%d train frames labelled; s_w=%.3f s_scale=%.5f eV/A^3 "
        "sd_w=%.3f sd_scale=%.5f eV/A^3",
        n_stress,
        len(train_graphs),
        s_w,
        s_scale,
        sd_w,
        sd_scale,
    )
    log.info(
        "Loss normalisation: normalize=%s f_scale=%.4f eV/A e_scale=%.4f eV/atom "
        "(e_w=%.3f f_w=%.3f)",
        normalize,
        f_scale,
        e_scale,
        e_w,
        f_w,
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    num_gpus = 1 if dev.type in ACCELERATOR_TYPES else 0
    report = CostReport(
        model_backend="hydragnn",
        dataset_label=Path(dataset_path).parent.name or Path(dataset_path).stem,
        base_model=str(gfm_logdir.name),
        dataset_path=str(Path(dataset_path).resolve()),
        n_train_frames=len(train_graphs),
        n_val_frames=len(val_graphs),
        epochs=int(epochs),
        num_gpus=num_gpus,
        device=str(dev),
        trainable_params=trainable_params,
        total_params=total_params,
        frozen_params=total_params - trainable_params,
        extra={
            "strategy": strategy,
            "head": GFM_HEAD_DATASETS[head_index],
            "head_index": head_index,
            "freeze_mode": freeze_mode,
            "load_pretrained": load_pretrained,
            "energy_weight": e_w,
            "force_weight": f_w,
            "normalize": normalize,
            "f_scale": f_scale,
            "e_scale": e_scale,
            "stress_weight": s_w,
            "s_scale": s_scale,
            "shear_stress_weight": sd_w,
            "sd_scale": sd_scale,
            "train_at_predicted_moments": bool(train_at_predicted_moments),
            "moment_size_weight": m_w,
            "n_train_stress_frames": n_stress,
            "supplement": supplement_record,
            "protocol": f"newhead-finetune-{strategy}",
            "energy_readout": readout,
            "energy_labels": energy_labels,
            "max_neighbours": max_neighbours,
            "head_activation": head_activation,
            "backbone_activation": backbone_activation,
            MAGNETIC_FEATURES_KEY: magnetic_features,
        },
    )

    if train_at_predicted_moments and m_w <= 0:
        raise ValueError(
            "train_at_predicted_moments needs a moment-size head (moment_size_weight > 0)"
        )
    loss_spec = _LossSpec(
        e_w,
        f_w,
        f_scale,
        e_scale,
        autocast_dtype,
        readout,
        s_w,
        s_scale,
        m_w,
        sd_w,
        sd_scale,
        bool(train_at_predicted_moments),
    )
    if not run:
        loader = DataLoader(train_graphs, batch_size=min(batch_size, len(train_graphs)))
        batch = next(iter(loader)).to(dev)
        loss = loss_spec(model, batch)
        log.info(
            "Dry-run forward OK; loss=%.6f %s",
            float(loss.detach()),
            loss_spec.describe_terms(loss_spec.last_terms),
        )
        return output_dir

    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=batch_size) if val_graphs else None
    # Without held-out data there is nothing to step a plateau on: warmup + cosine, no early stop.
    on_validation = val_loader is not None
    if on_validation:
        warmup_steps = int(len(train_loader) * epochs * warmup_frac) if warmup_frac > 0 else 0
        scheduler = _WarmupThenPlateau(
            optimizer,
            warmup_steps,
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=plateau_factor,
                patience=plateau_patience,
                threshold=early_stopping_min_delta,
                threshold_mode="abs",
            ),
        )
    else:
        scheduler = _warmup_cosine_scheduler(optimizer, len(train_loader), epochs, warmup_frac)
        if early_stopping_patience is not None:
            log.warning(
                "No validation data: early stopping is off and the LR follows warmup + cosine"
            )
    # Re-running the same command after a wall-time kill resumes from here; a checkpoint written
    # for any other input file or setting is refused (the key is the full effective configuration).
    train_ckpt = output_dir / TRAIN_CHECKPOINT
    gfm_dir = Path(gfm_logdir).expanduser().resolve()
    ckpt_key = {
        "dataset_sha256": _sha256_file(Path(dataset_path)),
        "validation_sha256": _sha256_file(Path(validation_dataset)) if validation_dataset else None,
        "elemental_reference_manifest_sha256": (
            _sha256_file(Path(elemental_reference_manifest))
            if elemental_reference_manifest
            else None
        ),
        "supplement_sha256": [_sha256_file(Path(p)) for p in (supplement_datasets or [])],
        "supplement_offsets_sha256": _sha256_file(Path(supplement_offsets))
        if supplement_offsets
        else None,
        "supplement_repeat": supplement_repeat,
        "gfm": str(gfm_dir),
        "gfm_checkpoint": gfm_checkpoint,
        "gfm_files_sha256": {
            p.name: _sha256_file(p)
            for p in sorted(gfm_dir.iterdir())
            if p.is_file() and p.suffix in (".pk", ".pt", ".pth", ".json")
        }
        if gfm_dir.is_dir()
        else None,
        "strategy": strategy,
        "head_index": head_index,
        "freeze_mode": freeze_mode,
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
        "val_fraction": val_fraction,
        "readout": readout,
        "energy_labels": energy_labels,
        "node_head_layers": node_head_layers,
        "max_neighbours": max_neighbours,
        "head_activation": head_activation,
        "backbone_activation": backbone_activation,
        "weights": [e_w, f_w, s_w, m_w],
        "normalize": normalize,
        "scales": [f_scale, e_scale, s_scale],
        "loss": loss_spec.checkpoint_record(),
        "grad_clip": grad_clip,
        "warmup_frac": warmup_frac,
        "early_stopping_patience": early_stopping_patience,
        "early_stopping_min_delta": early_stopping_min_delta,
        "plateau_factor": plateau_factor,
        "plateau_patience": plateau_patience,
        "charge": charge,
        "spin": spin,
        "magnetic_features": magnetic_features,
        "magnetic_induced_tolerance": magnetic_induced_tolerance,
    }
    with track_cost(report):
        train_keep_best(
            model,
            train_loader,
            val_loader,
            optimizer,
            loss_spec,
            dev=dev,
            epochs=epochs,
            n_train=len(train_graphs),
            n_val=len(val_graphs),
            train_mode=backbone_trainable,
            scheduler=scheduler,
            grad_clip=grad_clip,
            checkpoint_path=train_ckpt,
            checkpoint_key=ckpt_key,
            scheduler_step_on_validation=on_validation,
            early_stopping_patience=early_stopping_patience if on_validation else None,
            min_delta=early_stopping_min_delta,
            report=report,
        )

    node_sum = readout == NODE_SUM_READOUT
    ckpt_out = _save_single_head_logdir(
        model,
        output_dir,
        config_path=config_path,
        checkpoint_name=checkpoint_name,
        source_record=source_record,
        code_record=code_record,
        metadata={
            "strategy": strategy,
            "head": GFM_HEAD_DATASETS[head_index],
            "head_index": head_index,
            "freeze_mode": freeze_mode,
            "load_pretrained": load_pretrained,
            "checkpoint": checkpoint_name,
            "ft_config": ft_config,
            "energy_readout": readout,
            **(
                {
                    "node_head": {
                        "dim_headlayers": node_head_layers,
                        "activation": head_activation,
                    },
                    "backbone_activation": backbone_activation,
                }
                if node_sum
                else {}
            ),
            "radius": radius,
            "max_neighbours": max_neighbours,
            MAGNETIC_FEATURES_KEY: magnetic_features,
            "charge": charge,
            "spin": spin,
            "normalize": normalize,
            "f_scale": f_scale,
            "e_scale": e_scale,
            "stress_weight": s_w,
            "s_scale": s_scale,
            "shear_stress_weight": sd_w,
            "sd_scale": sd_scale,
            "train_at_predicted_moments": bool(train_at_predicted_moments),
            "moment_size_weight": m_w,
            "energy_convention": (
                HYDRAGNN_PRETRAINING_LABEL
                if energy_labels == "pretraining"
                else FORMATION_ENERGY_REFERENCE
            ),
        },
    )
    finetune_metadata = {
        "finetune": _finetune_protocol(
            strategy,
            head_index,
            freeze_mode,
            readout=readout,
            resumed_from=gfm_logdir if resume_metadata else None,
        )
    }
    if energy_labels == "pretraining":
        save_pretraining_label_convention(
            output_dir, ckpt_out, subset_manifest_path, inference_metadata=finetune_metadata
        )
    else:
        save_hydragnn_energy_convention(output_dir, ckpt_out, inference_metadata=finetune_metadata)
    report.write(output_dir / "cost.json")
    train_ckpt.unlink(
        missing_ok=True
    )  # the run is complete: the saved model supersedes the epoch checkpoint
    log.info(
        "New-head fine-tune complete [%s] -> %s (%.1fs, %.4f GPU-h)",
        strategy,
        output_dir,
        report.wall_time_s,
        report.gpu_hours,
    )
    return output_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", required=True, help="AL-collected extxyz dataset.")
    parser.add_argument(
        "--elemental-reference-manifest",
        default=None,
        help="DFT elemental references (required for --energy-labels formation).",
    )
    parser.add_argument("--energy-labels", default="formation", choices=list(ENERGY_LABELS))
    parser.add_argument("--readout", default=None, choices=list(READOUTS))
    parser.add_argument(
        "--node-head-layers",
        type=int,
        nargs="+",
        default=None,
        help=f"Hidden layers of a new node_sum head (default {list(DEFAULT_NODE_HEAD_LAYERS)}).",
    )
    parser.add_argument(
        "--head-activation",
        default=None,
        choices=list(ACTIVATIONS),
        help="Activation of a new node_sum head (default pretrained: the GFM's own).",
    )
    parser.add_argument(
        "--backbone-activation",
        default=None,
        choices=list(ACTIVATIONS),
        help="Activation after each message-passing layer (silu needs --strategy unfrozen).",
    )
    parser.add_argument("--max-neighbours", type=int, default=None)
    parser.add_argument(
        "--magnetic-cutoff",
        type=float,
        default=None,
        help="Add the frames' DFT moments as node inputs, pairing atoms within this cutoff (A).",
    )
    parser.add_argument(
        "--magnetic-elements",
        nargs="*",
        default=None,
        help="Magnetizable elements (required with --magnetic-cutoff; may be empty).",
    )
    parser.add_argument(
        "--magnetic-induced-tolerance",
        type=float,
        default=DEFAULT_INDUCED_TOLERANCE,
        help="Largest DFT moment (muB) allowed on an element not in --magnetic-elements.",
    )
    parser.add_argument("--magnetic-num-radial", type=int, default=DEFAULT_NUM_RADIAL)
    parser.add_argument("--magnetic-hidden-dim", type=int, default=DEFAULT_HIDDEN_DIM)
    parser.add_argument(
        "--magnetic-moment-scale",
        type=float,
        default=DEFAULT_MOMENT_SCALE,
        help="Moments are divided by this (Bohr magnetons) before entering the model.",
    )
    parser.add_argument(
        "--magnetic-moment-head",
        action="store_true",
        help="Predict the moment sizes from the sign pattern and the environment (needs "
        "--magnetic-cutoff); a request then sets only each site's direction.",
    )
    parser.add_argument("--magnetic-head-hidden-dim", type=int, default=DEFAULT_HEAD_HIDDEN_DIM)
    parser.add_argument(
        "--magnetic-sign-threshold",
        type=float,
        default=DEFAULT_SIGN_THRESHOLD,
        help="DFT moment (muB) from which a converged sign overrides the starting sign.",
    )
    parser.add_argument(
        "--magnetic-induced-moments",
        action="store_true",
        help="With --magnetic-moment-head: also predict the moments induced on every site "
        "without a direction (all elements), trained on their DFT moments.",
    )
    parser.add_argument(
        "--train-at-predicted-moments",
        action="store_true",
        help="Run the energy/force/stress pass at the predicted moments (the inference path) "
        "instead of the DFT moments; needs --magnetic-moment-head.",
    )
    parser.add_argument(
        "--moment-size-weight",
        type=float,
        default=1.0,
        help="Weight of the moment-size MSE (per muB^2) for a moment-head model.",
    )
    parser.add_argument("--output-dir", required=True, help="Output logdir.")
    parser.add_argument("--gfm-logdir", required=True, help="GFM dir (config.json + .pk).")
    parser.add_argument("--strategy", default="unfrozen", choices=list(STRATEGIES))
    parser.add_argument(
        "--head", default="OMat24", choices=["OMat24", "7", "branch-7"], help="Always branch-7."
    )
    parser.add_argument("--gfm-checkpoint", default=None, help="GFM .pk filename/path.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=12,
        help="Stop after this many epochs without a meaningful validation-loss improvement "
        "(0: never stop early).",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-4,
        help="Minimum validation-loss improvement counted as progress.",
    )
    parser.add_argument("--plateau-factor", type=float, default=0.5)
    parser.add_argument("--plateau-patience", type=int, default=4)
    # 3e-5: the Lux recipe (#171); 1e-4 already diverged on the unfrozen node-sum round-0 fine-tune.
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--validation-dataset",
        default=None,
        help="Validation partition for keeping the best epoch (replaces --val-fraction).",
    )
    parser.add_argument("--seed", type=int, required=True, help="Seed of every random stream.")
    parser.add_argument("--energy-weight", type=float, default=None)
    parser.add_argument("--force-weight", type=float, default=None)
    parser.add_argument(
        "--stress-weight",
        type=float,
        default=0.0,
        help="Weight of the stress MSE (frames with a stress label in info['stress'] or their "
        "calculator results); 0 disables it.",
    )
    parser.add_argument(
        "--shear-stress-weight",
        type=float,
        default=0.0,
        help="Weight of the MSE of the deviatoric (traceless) stress, scaled by its own RMS so the "
        "shear (C', C44) is not drowned by the pressure; 0 disables it.",
    )
    parser.add_argument(
        "--supplement-dataset",
        action="append",
        default=None,
        help="Labelled extxyz from another DFT code to add to training (repeatable; "
        "pretraining labels only).",
    )
    parser.add_argument(
        "--supplement-offsets",
        default=None,
        help="Per-element offsets record from scripts/datasets/near_equilibrium_qe.py offsets.",
    )
    parser.add_argument("--supplement-repeat", type=int, default=1)
    parser.add_argument(
        "--no-normalize",
        dest="normalize",
        action="store_false",
        help="Disable force/energy loss normalisation (use raw eV objective).",
    )
    parser.set_defaults(normalize=True)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--warmup-frac", type=float, default=0.05)
    parser.add_argument("--charge", type=float, default=0.0)
    parser.add_argument("--spin", type=float, default=0.0)
    parser.add_argument("--hydragnn-root", default=None)
    parser.add_argument(
        "--ft-repo", default=None, help="ORNL HydraGNN_GFM_FineTuning4Materials path."
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--checkpoint-name", default="ft_model.pk")
    parser.add_argument("--dry-run", action="store_true", help="Single forward/loss only.")
    args = parser.parse_args(argv)
    if (args.magnetic_cutoff is None) != (args.magnetic_elements is None):
        parser.error("--magnetic-cutoff and --magnetic-elements go together")
    if args.magnetic_moment_head and args.magnetic_cutoff is None:
        parser.error("--magnetic-moment-head needs --magnetic-cutoff and --magnetic-elements")
    if args.magnetic_induced_moments and not args.magnetic_moment_head:
        parser.error("--magnetic-induced-moments needs --magnetic-moment-head")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    finetune_hydragnn_newhead(
        args.dataset,
        args.output_dir,
        gfm_logdir=args.gfm_logdir,
        strategy=args.strategy,
        head=args.head,
        gfm_checkpoint=args.gfm_checkpoint,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        validation_dataset=args.validation_dataset,
        seed=args.seed,
        energy_weight=args.energy_weight,
        force_weight=args.force_weight,
        stress_weight=args.stress_weight,
        shear_stress_weight=args.shear_stress_weight,
        supplement_datasets=args.supplement_dataset,
        supplement_offsets=args.supplement_offsets,
        supplement_repeat=args.supplement_repeat,
        early_stopping_patience=args.early_stopping_patience or None,
        early_stopping_min_delta=args.early_stopping_min_delta,
        plateau_factor=args.plateau_factor,
        plateau_patience=args.plateau_patience,
        normalize=args.normalize,
        grad_clip=args.grad_clip,
        warmup_frac=args.warmup_frac,
        charge=args.charge,
        spin=args.spin,
        hydragnn_root=args.hydragnn_root,
        ft_repo=args.ft_repo,
        device=args.device,
        checkpoint_name=args.checkpoint_name,
        run=not args.dry_run,
        elemental_reference_manifest=args.elemental_reference_manifest,
        readout=args.readout,
        node_head_layers=args.node_head_layers,
        energy_labels=args.energy_labels,
        max_neighbours=args.max_neighbours,
        head_activation=args.head_activation,
        backbone_activation=args.backbone_activation,
        magnetic_features=(
            magnetic_spec(
                num_radial=args.magnetic_num_radial,
                cutoff=args.magnetic_cutoff,
                hidden_dim=args.magnetic_hidden_dim,
                moment_scale=args.magnetic_moment_scale,
                magnetizable_elements=args.magnetic_elements,
                moment_head=(
                    {
                        "hidden_dim": args.magnetic_head_hidden_dim,
                        "sign_threshold": args.magnetic_sign_threshold,
                        **({"induced": True} if args.magnetic_induced_moments else {}),
                    }
                    if args.magnetic_moment_head
                    else None
                ),
            )
            if args.magnetic_cutoff is not None
            else None
        ),
        magnetic_induced_tolerance=args.magnetic_induced_tolerance,
        moment_size_weight=args.moment_size_weight,
        train_at_predicted_moments=args.train_at_predicted_moments,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
