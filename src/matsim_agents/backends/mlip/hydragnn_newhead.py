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

"""HydraGNN decoder surgery: keep only branch-7 (OMat24), or grow a new single head.

Two energy readouts exist for a single-head model:

* ``graph`` -- branch-7's own head: ``E = MLP(sum_i h_i)``. The MLP acts after the sum
  over atoms, so ``E`` is not extensive: supercells of one crystal get different
  energies per atom.
* ``node_sum`` -- a per-atom head on branch-7's message-passing layers:
  ``E = sum_i f(h_i)``, extensive by construction. ``f`` is HydraGNN's own
  variable-size node head (``MLPNode`` of type ``"mlp"``).

Activations (node-sum models only, recorded in ``newhead.json``): ``pretrained`` keeps
the GFM's own activation (ReLU for BEST6); ``silu`` replaces it with SiLU in the new head
(``node_head.activation``) and/or after each message-passing layer of the backbone
(``backbone_activation``). The charge/spin conditioning modules keep the pretrained one.
ReLU makes the energy surface piecewise smooth, so forces jump across kinks; SiLU removes
those kinks. A SiLU backbone no longer matches its pretrained weights and must be trained
unfrozen.

Magnetic moments (``magnetic_features``, recorded in every ``newhead.json``, ``null`` when
absent): invariant per-atom moment scalars added after each message-passing layer, see
:mod:`~matsim_agents.backends.mlip.hydragnn_magnetic`.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

from matsim_agents.backends.mlip.hydragnn_magnetic import (
    MAGNETIC_FEATURES_KEY,
    check_magnetic_spec,
    install_magnetic_conditioning,
)

BRANCH_7 = "branch-7"
_PER_BRANCH_DICTS = (
    "graph_shared",
    "convs_node_hidden",
    "batch_norms_node_hidden",
    "convs_node_output",
    "batch_norms_node_output",
)


def keep_only_branch_7(model):
    """Delete every pretrained HydraGNN branch except branch-7 (OMat24), before any use.

    Branch-7's trained modules are kept by reference and re-keyed ``branch-0``;
    the other 15 branches are removed from the model, ``num_branches`` becomes 1,
    and HydraGNN's single-branch forward path evaluates branch-7 with no
    ``dataset_name`` routing. Returns ``model``.
    """
    import torch.nn as nn

    target = model.model if hasattr(getattr(model, "model", None), "graph_shared") else model
    if BRANCH_7 not in target.graph_shared:
        raise ValueError(
            f"HydraGNN model has no {BRANCH_7} (OMat24); branches: {list(target.graph_shared)}"
        )
    for name in _PER_BRANCH_DICTS:
        branches = getattr(target, name, None)
        if isinstance(branches, nn.ModuleDict) and BRANCH_7 in branches:
            setattr(target, name, nn.ModuleDict({"branch-0": branches[BRANCH_7]}))
    heads = nn.ModuleList()
    for head in target.heads_NN:
        if BRANCH_7 not in head:
            raise ValueError(f"HydraGNN head has no {BRANCH_7} (OMat24); branches: {list(head)}")
        heads.append(nn.ModuleDict({"branch-0": head[BRANCH_7]}))
    target.heads_NN = heads
    target.num_branches = 1
    for kind, specs in (getattr(target, "config_heads", None) or {}).items():
        kept = [dict(spec, type="branch-0") for spec in specs if spec.get("type") == BRANCH_7]
        if len(kept) != 1:
            raise ValueError(f"HydraGNN config_heads[{kind!r}] has no single {BRANCH_7} entry")
        target.config_heads[kind] = kept
    if target is not model:
        # Wrappers (MultiTaskModelMP) hold duplicate references to the full decoder.
        for name in ("graph_shared", "heads_NN"):
            model._modules.pop(name, None)
        model.num_branches = 1
    restored = getattr(model, "_hydragnn_checkpoint_state_keys", None)
    if restored is not None:
        # Every kept tensor must be a strictly restored checkpoint tensor (branch-7's
        # re-keyed as branch-0); record the pruned key set for later validation.
        kept = tuple(model.state_dict())
        restored = set(restored)
        foreign = [k for k in kept if k.replace(".branch-0.", f".{BRANCH_7}.") not in restored]
        if foreign:
            raise ValueError(f"Pruned HydraGNN tensors not from the checkpoint: {foreign[:3]}")
        model._hydragnn_checkpoint_state_keys = kept
    return model


GRAPH_READOUT = "graph"
NODE_SUM_READOUT = "node_sum"
READOUTS = (GRAPH_READOUT, NODE_SUM_READOUT)


def _decoder_target(model):
    return model.model if hasattr(getattr(model, "model", None), "graph_shared") else model


PRETRAINED_ACTIVATION = "pretrained"
SILU_ACTIVATION = "silu"
ACTIVATIONS = (PRETRAINED_ACTIVATION, SILU_ACTIVATION)


def check_activation(name: str, what: str) -> str:
    """Return ``name`` if it is a supported activation choice; raise otherwise."""
    if name not in ACTIVATIONS:
        raise ValueError(f"{what} must be one of {ACTIVATIONS}; got {name!r}")
    return name


# HydraGNN builds these conditioning modules lazily (at checkpoint load or first forward)
# with whatever ``Base.activation_function`` is at that moment.
_LAZY_CONDITIONING_BUILDERS = ("_ensure_graph_conditioner", "_ensure_graph_pool_projector")


class _BuildWithActivation:
    """Run a lazy HydraGNN module builder with a fixed activation in place."""

    def __init__(self, target, builder, activation):
        self.target = target
        self.builder = builder
        self.activation = activation

    def __call__(self, *args, **kwargs):
        current = self.target.activation_function
        self.target.activation_function = self.activation
        try:
            return self.builder(*args, **kwargs)
        finally:
            self.target.activation_function = current


def set_backbone_activation(model, activation: str):
    """Set the activation applied after each message-passing layer (``Base.activation_function``).

    ``pretrained`` leaves the model unchanged. Modules built earlier keep the activation
    they were built with (the node head). The graph conditioner and the pooled-conditioning
    projector always keep the pretrained activation: HydraGNN builds them lazily, so without
    this a fresh fine-tune (conditioner loaded from the GFM before the swap) and a rebuilt
    model (swap first, conditioner loaded after) would differ. Their activations hold no
    tensors, so strict checkpoint loading cannot catch that. Returns ``model``.
    """
    import torch.nn as nn

    if check_activation(activation, "backbone activation") == SILU_ACTIVATION:
        target = _decoder_target(model)
        pretrained = target.activation_function
        for name in _LAZY_CONDITIONING_BUILDERS:
            builder = getattr(target, name, None)
            if builder is not None and not isinstance(builder, _BuildWithActivation):
                setattr(target, name, _BuildWithActivation(target, builder, pretrained))
        target.activation_function = nn.SiLU()
    return model


def newhead_field(newhead: dict, key: str):
    """A field every ``newhead.json`` written by ``finetune_hydragnn_newhead`` records.

    Files that lack it come from an earlier fine-tuner and are refused, not given defaults.
    """
    if newhead.get(key) is None:
        raise ValueError(f"newhead.json does not record {key!r}; retrain the head")
    return newhead[key]


def newhead_magnetic(newhead: dict) -> dict | None:
    """The ``magnetic_features`` a ``newhead.json`` declares (``None``: no moment inputs).

    Every file records the key, ``null`` included; a file without it is refused.
    """
    if MAGNETIC_FEATURES_KEY not in newhead:
        raise ValueError(
            f"newhead.json does not record {MAGNETIC_FEATURES_KEY!r}; retrain the head"
        )
    return check_magnetic_spec(newhead[MAGNETIC_FEATURES_KEY])


def initializer_magnetic(logdir: str | os.PathLike[str]) -> dict | None:
    """The ``magnetic_features`` a fine-tune started from ``logdir`` inherits.

    ``None`` for the GFM (no ``newhead.json``) and for a non-magnetic fine-tune (``null``).
    An unreadable or malformed ``newhead.json`` raises instead of passing as non-magnetic.
    """
    path = Path(logdir) / "newhead.json"
    if not path.exists():
        return None
    try:
        newhead = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: unreadable newhead.json ({exc})") from exc
    if not isinstance(newhead, dict):
        raise ValueError(f"{path}: newhead.json is not a JSON object")
    return newhead_magnetic(newhead)


def newhead_activations(newhead: dict) -> tuple[str, str]:
    """``(head, backbone)`` activations a ``newhead.json`` declares.

    A node-sum model records both; a graph-readout model keeps the pretrained ones and must
    record neither.
    """
    if newhead_readout(newhead) != NODE_SUM_READOUT:
        if "node_head" in newhead or "backbone_activation" in newhead:
            raise ValueError("node_head and backbone_activation apply only to node_sum models")
        return PRETRAINED_ACTIVATION, PRETRAINED_ACTIVATION
    node_head = newhead_field(newhead, "node_head")
    if not isinstance(node_head, dict) or node_head.get("activation") is None:
        raise ValueError("newhead.json does not record 'node_head.activation'; retrain the head")
    head, backbone = node_head["activation"], newhead_field(newhead, "backbone_activation")
    check_activation(head, "newhead.json node_head.activation")
    check_activation(backbone, "newhead.json backbone_activation")
    return head, backbone


def install_node_sum_head(model, dim_headlayers, activation: str = PRETRAINED_ACTIVATION):
    """Replace the single (branch-7) graph head with a fresh per-atom energy head.

    ``model`` must already hold only branch-7 (:func:`keep_only_branch_7`). The
    message-passing layers are kept; the graph-level decoder is deleted and one
    ``MLPNode`` of type ``"mlp"`` (one MLP shared by every atom, any atom count)
    becomes ``branch-0``. Each atom's output is its energy; the structure energy
    is their sum (:func:`structure_energies`). ``activation`` is the head's own
    (``pretrained``: the model's current activation). Returns ``model``.
    """
    import torch.nn as nn
    from hydragnn.models.Base import MLPNode

    layers = [int(d) for d in dim_headlayers]
    if not layers or any(d < 1 for d in layers):
        raise ValueError(f"node head needs at least one positive layer width; got {layers}")
    target = _decoder_target(model)
    if getattr(target, "num_branches", None) != 1 or list(target.graph_shared) != ["branch-0"]:
        raise ValueError("install the node head on a model already reduced to branch-7")
    check_activation(activation, "node head activation")
    act = nn.SiLU() if activation == SILU_ACTIVATION else target.activation_function
    reference = next(target.parameters())
    head = MLPNode(
        target.hidden_dim,
        1 + int(target.var_output),
        1,
        layers,
        "mlp",
        act,
    ).to(device=reference.device, dtype=reference.dtype)
    target.graph_shared = nn.ModuleDict({})
    target.heads_NN = nn.ModuleList([nn.ModuleDict({"branch-0": head})])
    target.head_type = ["node"]
    target.head_dims = [1]
    target.num_heads = 1
    target.config_heads = {
        "node": [{"type": "branch-0", "architecture": {"type": "mlp", "dim_headlayers": layers}}]
    }
    target.num_branches = 1
    if target is not model:
        for name in ("graph_shared", "heads_NN"):
            model._modules.pop(name, None)
    return model


def structure_energies(pred, batch, num_graphs: int, readout: str):
    """Per-structure energies ``[num_graphs]`` from a single-head HydraGNN output."""
    import torch

    out = pred[0] if isinstance(pred, (list, tuple)) else pred
    out = out[:, :1].squeeze(-1) if out.dim() == 2 else out
    if readout == GRAPH_READOUT:
        if out.shape[0] != num_graphs:
            raise ValueError(f"graph readout gave {out.shape[0]} values for {num_graphs} graphs")
        return out
    if readout == NODE_SUM_READOUT:
        if out.shape[0] != batch.shape[0]:
            raise ValueError(f"node readout gave {out.shape[0]} values for {batch.shape[0]} atoms")
        return torch.zeros(num_graphs, dtype=out.dtype, device=out.device).index_add(0, batch, out)
    raise ValueError(f"energy readout must be one of {READOUTS}; got {readout!r}")


def newhead_readout(newhead: dict) -> str:
    """The energy readout a ``newhead.json`` declares."""
    readout = newhead_field(newhead, "energy_readout")
    if readout not in READOUTS:
        raise ValueError(f"newhead.json energy_readout must be one of {READOUTS}; got {readout!r}")
    return readout


def rebuild_single_head(model, newhead: dict, *, ft_repo=None):
    """Rebuild a fine-tuned single-head decoder on a freshly built GFM, before loading weights."""
    from matsim_agents.backends.mlip.config import HYDRAGNN_INFERENCE_HEAD_INDEX

    if newhead.get("head_index") != HYDRAGNN_INFERENCE_HEAD_INDEX:
        raise ValueError(
            f"newhead.json head_index={newhead.get('head_index')!r}; only models fine-tuned "
            "from branch-7 (OMat24) are allowed"
        )
    head_act, backbone_act = newhead_activations(newhead)
    magnetic = newhead_magnetic(newhead)
    if newhead_readout(newhead) == NODE_SUM_READOUT:
        model = keep_only_branch_7(model)
        # Head first: a ``pretrained`` head must keep the GFM's activation.
        model = install_node_sum_head(model, newhead["node_head"]["dim_headlayers"], head_act)
        model = set_backbone_activation(model, backbone_act)
    else:
        model = apply_newhead_surgery(model, newhead["ft_config"], ft_repo=ft_repo, freeze=False)
    if magnetic is None:
        return model
    return install_magnetic_conditioning(
        model, magnetic, radius=float(newhead_field(newhead, "radius"))
    )


FT_PIN_PATH = Path(__file__).with_name("hydragnn_ft_pin.json")


def verify_ft_repo(ft_repo: str | Path | None = None) -> dict:
    """Refuse unless the fine-tuning repo is the clean checkout pinned in ``hydragnn_ft_pin.json``.

    Checks the git commit, that tracked files are unmodified, and the SHA-256 of every pinned
    file. Returns the record that fine-tuning writes into ``hydragnn-source.json``.
    """
    import hashlib
    import json
    import subprocess

    source = ft_repo or os.environ.get("HYDRAGNN_FT_REPO")
    if not source:
        raise ValueError("Set ft_repo or HYDRAGNN_FT_REPO to the fine-tuning repository")
    repo = Path(source).expanduser().resolve()
    pin = json.loads(FT_PIN_PATH.read_text(encoding="utf-8"))
    hint = (
        f"Clone {pin['repository']} and check out {pin['commit']} "
        "(docs/hydragnn-frozen-source.md); do not use another version."
    )

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, timeout=60
        ).stdout.strip()

    try:
        actual = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
    except (subprocess.SubprocessError, OSError) as exc:
        raise ValueError(f"{repo} is not a readable git checkout ({exc}). {hint}") from exc
    if actual != pin["commit"]:
        raise ValueError(
            f"fine-tuning repo {repo} is at {actual}, not the pinned {pin['commit']}. {hint}"
        )
    if dirty:
        raise ValueError(
            f"fine-tuning repo {repo} has uncommitted changes to tracked files. {hint}"
        )
    hashes = {}
    for name, expected in pin["files"].items():
        path = repo / name
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found. {hint}")
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if hashes[name] != expected:
            raise ValueError(
                f"{path} has SHA-256 {hashes[name]}, not the pinned {expected}. {hint}"
            )
    return {"repository": pin["repository"], "commit": actual, "files": hashes}


def check_recorded_ft_repo(logdir: str | Path, verified: dict) -> None:
    """Refuse when a logdir recorded a different surgery source than the verified checkout.

    Models fine-tuned before the pin existed have no ``ft_repo`` record and are accepted.
    """
    import json

    path = Path(logdir) / "hydragnn-source.json"
    if not path.is_file():
        return
    recorded = json.loads(path.read_text(encoding="utf-8")).get("ft_repo")
    if recorded is None:
        return
    if recorded.get("commit") != verified["commit"] or recorded.get("files") != verified["files"]:
        raise ValueError(
            f"{path} was trained with head-surgery source {recorded.get('commit')} "
            f"{recorded.get('files')}, but the verified checkout is {verified['commit']} "
            f"{verified['files']}; changing the pin would change this model. Check out the "
            "recorded version or retrain."
        )


def load_update_model(ft_repo: str | Path | None = None):
    """Import the pinned ``utils/update_model.py`` by file path (after :func:`verify_ft_repo`).

    The module name ``utils`` collides with HydraGNN's own ``utils`` on
    ``sys.path``, so we load it directly from the repo file to avoid shadowing.
    """
    verify_ft_repo(ft_repo)
    repo = Path(ft_repo or os.environ["HYDRAGNN_FT_REPO"]).expanduser().resolve()
    path = repo / "utils" / "update_model.py"
    spec = importlib.util.spec_from_file_location("ornl_update_model", str(path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def apply_newhead_surgery(model, ft_config: dict, *, ft_repo=None, freeze: bool = True):
    """Replace the decoder with a single fresh ``branch-0`` head (+ optional freeze).

    Uses ORNL ``update_architecture`` (and ``apply_freeze_mode`` when ``freeze``)
    directly so the surgery matches the reference implementation. Returns the
    updated model.
    """
    um = load_update_model(ft_repo)
    model = um.update_architecture(model, ft_config)
    if freeze:
        model = um.apply_freeze_mode(model, ft_config)
    return model
