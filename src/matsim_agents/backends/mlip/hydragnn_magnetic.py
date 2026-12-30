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

"""Per-atom magnetic moments as extra node inputs to the HydraGNN branch-7 backbone.

The moments ``m_i`` (vectors; collinear moments lie on ``z``) enter only through scalars
that are invariant under:

* a joint rotation of the lattice and the spins, and also a spin-only rotation (the
  symmetry of a Hamiltonian without spin-orbit coupling);
* time reversal ``m -> -m``;
* atom permutation and periodic translation.

Per atom ``i`` the scalars are ``|m_i|`` and ``K`` radial channels
``c_i^k = sum_j phi_k(r_ij) (m_i . m_j)`` over the model's own edges. ``phi_k`` is a sine
Bessel basis times a cosine cutoff, so ``c`` is smooth in the positions and contributes to
the autograd forces. Ferromagnetic and antiferromagnetic orders differ in the sign of
``m_i . m_j``.

Injection: after each message-passing layer's graph conditioning, the invariant node
features gain ``spin_mlp_l(f_i) * gate_l(h_i)``. ``spin_mlp_l`` has no biases and its last
layer starts at zero. So at installation the model is the pretrained model, and a
structure whose moments are all zero keeps the pretrained output whatever is learned.
The PaiNN vector channel is left alone: putting ``m_i`` there would tie spin to lattice
directions (spin-orbit-like) and break the time-reversal and spin-rotation invariance.

Without a moment-size head, moments are inputs only. The record lists the
``magnetizable_elements`` the model was trained to treat as carrying moments. At inference
(:func:`requested_moments`) a structure's moments come from its per-site ``initial_magmoms``,
else from a per-element map supplied with the task, else they are zero when the structure
holds no magnetizable element. A structure holding one with neither is refused, so moments
are needed only where magnetism is studied.

Moment-size head (``moment_head`` in the record): the request then fixes only each site's
direction ``s_i`` (a unit vector, or 0 for a site without a moment). The sizes are predicted
from the local environment and the order, as per-atom outputs of the shared backbone, the
multi-task HydraGNN of Lupo Pasini, Zhang, Reeve & Choi, Mach. Learn.: Sci. Technol. 3,
025007 (2022), doi:10.1088/2632-2153/ac6a51, where atomic moments of FePt were predicted
alongside the mixing enthalpy. Here two passes share the weights:

1. the backbone runs with input moments ``s_i``; a head on its last node features gives
   ``|m_i| = softplus(MLP(h_i))``, so the size depends on the order (Cr carries a moment in
   AFM and loses it in FM) as well as on the environment;
2. the energy pass runs with ``m_i = |m_i| s_i``.

Forces and stress are derivatives of the second pass through the predicted sizes too, so the
model is conservative. At the DFT self-consistent moments ``dE/dm`` vanishes, so this total
derivative is what the Hellmann-Feynman forces of a labelled frame measure. Training
(:func:`moment_pattern`) takes ``s_i`` from the frame's starting pattern, as a policy gives it
at inference, corrected where the SCF reversed a moment. The energy pass is then trained at
the DFT sizes along ``s_i``, and pass 1 on the sizes.

Induced moments (``induced`` in the moment head): the surrogate then reproduces the DFT
moment on every site, whatever its element. A site with an imposed direction keeps the size
head above. A site without one (``s_i = 0``: an element the policy gives no direction, or a
site started at zero) gets the moment its neighbours induce,
``m_i = sum_j sum_k a_ik phi_k(r_ij) |m_j| s_j``, with ``a_i = MLP(h_i)`` (``num_radial``
channels, last layer starting at zero), the radial basis ``phi_k`` of the pair features and
the neighbours' predicted moments as sources (a collapsed moment induces nothing). The form
is a sum of neighbour moments with invariant coefficients, so it rotates with the spins,
reverses under ``m -> -m`` and vanishes in a non-magnetic state (all ``s_j = 0``); the sign
relative to the neighbours (parallel or antiparallel) is learned. It is trained on the DFT
moment vectors of those sites, and the energy pass then runs at the DFT moments of every
site, as it is evaluated at inference. No element list enters: which sites carry an induced
moment is what the DFT labels say.
"""

from __future__ import annotations

import math

import numpy as np

from matsim_agents.core.magnetic_labels import STARTING_MOMENTS_ARRAY, dft_moments
from matsim_agents.core.site_moments import MagneticMomentsError

MAGNETIC_FEATURES_KEY = "magnetic_features"
MAGMOM_ATTR = "magmom"
_SPEC_KEYS = ("num_radial", "cutoff", "hidden_dim", "moment_scale", "magnetizable_elements")
MOMENT_HEAD_KEY = "moment_head"
_HEAD_KEYS = ("hidden_dim", "sign_threshold")
# Optional: induced moments on every site without an imposed direction (absent: off).
INDUCED_KEY = "induced"
# Defaults of a moment-size head: MLP width, and the DFT moment (muB) below which a site
# keeps its starting sign rather than its converged one.
DEFAULT_HEAD_HIDDEN_DIM = 64
DEFAULT_SIGN_THRESHOLD = 0.1
# Defaults for a new record: radial channels, MLP width, and the moment unit (Bohr magnetons).
DEFAULT_NUM_RADIAL = 8
DEFAULT_HIDDEN_DIM = 64
DEFAULT_MOMENT_SCALE = 1.0
# Largest DFT moment (muB) a training frame may carry on an element not declared magnetizable.
DEFAULT_INDUCED_TOLERANCE = 0.5


def _element_list(elements, what: str) -> list[str]:
    from ase.data import chemical_symbols

    if isinstance(elements, str) or not all(isinstance(e, str) for e in elements):
        raise ValueError(f"{what} must be a list of element symbols; got {elements!r}")
    unknown = sorted(set(elements) - set(chemical_symbols[1:]))
    if unknown:
        raise ValueError(f"{what} holds unknown element symbols {unknown}")
    return sorted(set(elements))


def magnetic_spec(
    num_radial: int,
    cutoff: float,
    hidden_dim: int,
    moment_scale: float,
    magnetizable_elements,
    moment_head: dict | None = None,
) -> dict:
    """A validated ``magnetic_features`` record (as stored in ``newhead.json``).

    ``magnetizable_elements`` are the elements whose moments must be given at inference;
    a structure without any of them is evaluated at zero moments. ``moment_head``
    (``{"hidden_dim", "sign_threshold"}``, optionally ``"induced": true``) adds the moment-size
    head, and with ``induced`` the induced moments of the sites without a direction; a record
    without it has none.
    """
    spec = {
        "num_radial": int(num_radial),
        "cutoff": float(cutoff),
        "hidden_dim": int(hidden_dim),
        "moment_scale": float(moment_scale),
        "magnetizable_elements": _element_list(magnetizable_elements, "magnetizable_elements"),
    }
    if spec["num_radial"] < 1 or spec["hidden_dim"] < 1:
        raise ValueError(f"magnetic num_radial and hidden_dim must be positive; got {spec}")
    if not (spec["cutoff"] > 0 and spec["moment_scale"] > 0):
        raise ValueError(f"magnetic cutoff and moment_scale must be positive; got {spec}")
    if moment_head is not None:
        if not isinstance(moment_head, dict) or set(moment_head) not in (
            set(_HEAD_KEYS),
            {*_HEAD_KEYS, INDUCED_KEY},
        ):
            raise ValueError(
                f"moment_head must record exactly {_HEAD_KEYS} (and optionally "
                f"{INDUCED_KEY!r}); got {moment_head!r}"
            )
        head = {
            "hidden_dim": int(moment_head["hidden_dim"]),
            "sign_threshold": float(moment_head["sign_threshold"]),
        }
        if INDUCED_KEY in moment_head:
            if not isinstance(moment_head[INDUCED_KEY], bool):
                raise ValueError(f"moment_head {INDUCED_KEY!r} must be true or false")
            head[INDUCED_KEY] = moment_head[INDUCED_KEY]
        if head["hidden_dim"] < 1 or not (
            head["sign_threshold"] >= 0 and math.isfinite(head["sign_threshold"])
        ):
            raise ValueError(f"moment_head needs hidden_dim >= 1 and sign_threshold >= 0; {head}")
        spec[MOMENT_HEAD_KEY] = head
    return spec


def check_magnetic_spec(spec) -> dict | None:
    """Validate a recorded ``magnetic_features`` value; ``None`` means no magnetic inputs."""
    if spec is None:
        return None
    allowed = (set(_SPEC_KEYS), {*_SPEC_KEYS, MOMENT_HEAD_KEY})
    if not isinstance(spec, dict) or set(spec) not in allowed:
        raise ValueError(
            f"magnetic_features must record exactly {_SPEC_KEYS} (and optionally "
            f"{MOMENT_HEAD_KEY!r}); got {spec!r}"
        )
    return magnetic_spec(**spec)


def moment_head(spec: dict | None) -> dict | None:
    """The moment-size head a ``magnetic_features`` record declares (``None``: none)."""
    return None if spec is None else spec.get(MOMENT_HEAD_KEY)


def predicts_induced(spec: dict | None) -> bool:
    """Whether a ``magnetic_features`` record predicts induced moments on undirected sites."""
    head = moment_head(spec)
    return bool(head is not None and head.get(INDUCED_KEY, False))


def moment_vectors(moments) -> np.ndarray:
    """``(N, 3)`` moment vectors from collinear ``(N,)`` or non-collinear ``(N, 3)`` moments."""
    m = np.asarray(moments, dtype=np.float64)
    if m.ndim == 1:
        m = np.stack([np.zeros_like(m), np.zeros_like(m), m], axis=1)
    if m.ndim != 2 or m.shape[1] != 3:
        raise ValueError(f"magnetic moments must have shape (N,) or (N, 3); got {m.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError("magnetic moments must be finite")
    return m


def _checked(atoms, m, what: str) -> np.ndarray:
    m = moment_vectors(m)
    if m.shape[0] != len(atoms):
        raise ValueError(f"{what} has {m.shape[0]} moments for {len(atoms)} atoms")
    return m


def labelled_moments(atoms) -> np.ndarray:
    """The DFT moments a training frame was labelled with (``magmoms``), as ``(N, 3)``.

    A magnetic model is trained on the energy and forces at these moments, so a frame
    without them is refused rather than treated as non-magnetic.
    """
    moments = dft_moments(atoms)
    if moments is not None:
        return _checked(atoms, moments, "frame magmoms")
    raise ValueError(
        "a magnetic model needs per-atom DFT moments ('magmoms') on every training frame"
    )


def check_element_moments(element_moments, spec: dict | None) -> dict[str, float] | None:
    """Validate a per-element collinear moment map (muB) against a model's ``spec``.

    ``None`` means no map. A map needs a magnetic model, finite values, and only the
    model's magnetizable elements (it was never taught a moment on any other).
    """
    if element_moments is None:
        return None
    if spec is None:
        raise ValueError("magnetic_moments were given but the model has no magnetic inputs")
    moments = {str(k): float(v) for k, v in dict(element_moments).items()}
    _element_list(list(moments), "magnetic_moments keys")
    if not all(math.isfinite(v) for v in moments.values()):
        raise ValueError(f"magnetic_moments must be finite; got {moments}")
    foreign = sorted(set(moments) - set(spec["magnetizable_elements"]))
    if foreign:
        raise ValueError(
            f"magnetic_moments name {foreign}, which the model does not treat as magnetizable "
            f"(magnetizable_elements={spec['magnetizable_elements']})"
        )
    return moments


MOMENT_PATTERNS = ("element", "afm_sublattice", "random_signs")
# Midway between the first (sqrt(3)/2 a) and second (a) bcc neighbour shells, in units of the
# shortest interatomic distance: the bonds that alternate in a two-sublattice (B2-type) order.
_AFM_BOND_FACTOR = (1.0 + 2.0 / math.sqrt(3.0)) / 2.0


def check_moment_pattern(pattern: str, seed, element_moments) -> None:
    """Validate a per-site sign pattern for the per-element moment map."""
    if pattern not in MOMENT_PATTERNS:
        raise ValueError(f"moment_pattern must be one of {MOMENT_PATTERNS}; got {pattern!r}")
    if pattern != "element" and element_moments is None:
        raise ValueError(f"moment_pattern {pattern!r} signs the magnetic_moments map; give one")
    if (pattern == "random_signs") != (seed is not None):
        raise ValueError("moment_pattern_seed is required with random_signs and only with it")


def _random_signs(seed: int, n: int) -> np.ndarray:
    """Sign of atom ``i`` from ``sha256(seed:i)``: fixed per index, so it stays with the atom
    through dynamics, species swaps and NEB images, and does not depend on ``n``."""
    import hashlib

    return np.array(
        [1.0 if hashlib.sha256(f"{seed}:{i}".encode()).digest()[0] & 1 else -1.0 for i in range(n)]
    )


def _afm_sublattice_signs(atoms) -> np.ndarray:
    """+1/-1 from the lowest eigenvector of the nearest-neighbour graph (bonds up to midway
    between the first two bcc shells): on a two-sublattice lattice its signs are the two
    sublattices, and a defect (an interstitial, a boundary) or thermal motion only perturbs it
    near itself instead of flipping or refusing the cell. Each connected part starts with +1 at
    its lowest index. Refused when an atom is its own nearest neighbour (one-site cell) or more
    than a fifth of the nearest-neighbour bonds join like signs (fcc, hcp): that structure has
    no two-sublattice order."""
    from ase.neighborlist import neighbor_list
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import eigsh

    n = len(atoms)
    if n == 0:
        return np.zeros(0)
    # Grown from 3 A: a 6 A list on every MD step costs ~50x more than the short one.
    for cutoff in (3.0, 4.5, 6.0):
        pi, pd = neighbor_list("id", atoms, cutoff)
        counts = np.bincount(pi, minlength=n)
        if counts.min() >= 4:
            break
    if counts.min() == 0:
        raise MagneticMomentsError("afm_sublattice: an atom has no neighbour within 6 A")
    # First-shell distance: the median over atoms of the 4th-nearest distance (inside the first
    # shell of bcc, fcc and hcp), so neither a defect nor thermal motion sets it. Only neighbours
    # within 1.5x an atom's nearest count: that excludes a chain's or a sheet's second neighbour
    # (2x, sqrt(3)x) but keeps a thermally stretched first shell.
    order = np.lexsort((pd, pi))
    sorted_d = pd[order]
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    near = sorted_d <= 1.5 * sorted_d[starts][pi[order]]
    k = np.minimum(np.bincount(pi[order][near], minlength=n), 4)
    shell = float(np.median(sorted_d[starts + k - 1]))
    i, j = neighbor_list("ij", atoms, shell * _AFM_BOND_FACTOR)
    if np.any(i == j):
        raise MagneticMomentsError(
            "afm_sublattice: an atom is its own nearest neighbour (one-site cell); "
            "use a cell holding both sublattices"
        )
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    n_parts, labels = connected_components(graph, directed=False)
    signs = np.ones(n)
    for part in range(n_parts):
        idx = np.flatnonzero(labels == part)
        if len(idx) < 2:
            continue
        sub = graph[idx][:, idx]
        if len(idx) == 2:
            vec = np.array([1.0, -1.0])
        else:
            # Fixed start vector: ARPACK's default is random, and near-zero entries must not flip.
            v0 = np.random.default_rng(0).random(len(idx))
            vec = eigsh(sub.astype(float), k=1, which="SA", v0=v0)[1][:, 0]
        # A defect can localize the eigenvector: entries far below its peak have no reliable
        # sign, so they are filled outward from the reliable ones, opposite to their neighbours.
        part_signs = np.where(np.abs(vec) > 1e-8 * np.abs(vec).max(), np.sign(vec), 0.0)
        while not part_signs.all():
            todo = np.flatnonzero(part_signs == 0)
            pull = sub[todo] @ part_signs
            wave = pull != 0
            part_signs[todo[wave]] = -np.sign(pull[wave])
            if not wave.any():
                # Signed neighbours that cancel: take the opposite of the lowest-index one.
                a = todo[np.flatnonzero(sub[todo] @ np.abs(part_signs))[0]]
                nb = sub[a].indices[part_signs[sub[a].indices] != 0].min()
                part_signs[a] = -part_signs[nb]
        signs[idx] = part_signs * part_signs[0]
    like = int(np.count_nonzero(signs[i] == signs[j])) // 2
    total = len(i) // 2
    if like > 0.2 * total:
        raise MagneticMomentsError(
            f"afm_sublattice: {like} of {total} nearest-neighbour bonds join like signs; "
            "this structure has no two-sublattice order"
        )
    return signs


def pattern_signs(atoms, pattern: str, seed=None) -> np.ndarray:
    """Per-site signs ``(N,)`` that ``pattern`` puts on the per-element moment map."""
    if pattern == "element":
        return np.ones(len(atoms))
    if pattern == "random_signs":
        return _random_signs(int(seed), len(atoms))
    if pattern == "afm_sublattice":
        return _afm_sublattice_signs(atoms)
    raise ValueError(f"unknown moment_pattern {pattern!r}")


def requested_moments(
    atoms, spec: dict, element_moments=None, pattern: str = "element", seed=None
) -> np.ndarray:
    """The moments to evaluate a magnetic model at, as ``(N, 3)``.

    In order: the structure's per-site ``initial_magmoms``; else ``element_moments`` (a
    per-element map in muB, checked by :func:`check_element_moments`), signed per site by
    ``pattern`` (:func:`pattern_signs`: ``element`` all +, ``afm_sublattice`` the two
    nearest-neighbour sublattices, ``random_signs`` a seeded disordered-local-moment
    pattern); else zeros when no atom is of a magnetizable element. A structure holding a
    magnetizable element with neither is refused: zero moments there would silently pick
    the non-magnetic state.
    """
    if "initial_magmoms" in atoms.arrays:
        try:
            return _checked(atoms, atoms.arrays["initial_magmoms"], "initial_magmoms")
        except ValueError as exc:
            raise MagneticMomentsError(str(exc)) from exc
    symbols = atoms.get_chemical_symbols()
    magnetizable = sorted(set(symbols) & set(spec["magnetizable_elements"]))
    if element_moments is not None:
        missing = [e for e in magnetizable if e not in element_moments]
        if missing:
            raise MagneticMomentsError(
                f"magnetic_moments give no moment for magnetizable {missing}"
            )
        sizes = np.array([element_moments.get(s, 0.0) for s in symbols])
        if not sizes.any():
            # Nothing carries a moment (e.g. a pure W or hcp Hf cell): no pattern to place.
            return moment_vectors(sizes)
        return moment_vectors(sizes * pattern_signs(atoms, pattern, seed))
    if magnetizable:
        raise MagneticMomentsError(
            f"this structure holds magnetizable {magnetizable}: give its moments as per-site "
            "initial_magmoms (atoms.set_initial_magnetic_moments) or as the task's per-element "
            "mlip.magnetic_moments (0 for a non-magnetic state)"
        )
    return np.zeros((len(atoms), 3))


def check_training_moments(frames, spec: dict, induced_tolerance: float) -> None:
    """Refuse frames whose DFT moments exceed ``induced_tolerance`` (muB) on an element
    outside ``spec['magnetizable_elements']``: at inference that element would get zero.

    Small induced moments (e.g. on a host next to a magnetic solute) pass.
    """
    if not (induced_tolerance >= 0 and math.isfinite(induced_tolerance)):
        raise ValueError(
            f"induced moment tolerance must be finite and >= 0; got {induced_tolerance}"
        )
    allowed = set(spec["magnetizable_elements"])
    worst: dict[str, float] = {}
    for atoms in frames:
        size = np.linalg.norm(labelled_moments(atoms), axis=1)
        for symbol, value in zip(atoms.get_chemical_symbols(), size, strict=True):
            if symbol not in allowed and value > induced_tolerance:
                worst[symbol] = max(worst.get(symbol, 0.0), float(value))
    if worst:
        raise ValueError(
            f"DFT moments up to {worst} muB on elements outside magnetizable_elements="
            f"{sorted(allowed)} (tolerance {induced_tolerance} muB); declare them magnetizable"
        )


def check_induced_sources(frames, spec: dict, tolerance: float) -> None:
    """Refuse frames with DFT moments above ``tolerance`` (muB) but no directed site.

    An induced-moment head predicts every undirected site from its directed neighbours
    (:func:`induced_targets`), so in a frame whose training pattern (:func:`moment_pattern`)
    has no direction at all every predicted moment is zero whatever the weights. Training on
    such a frame would ask the energy pass for moments inference cannot reproduce, e.g. an
    Fe-only frame without a starting pattern when only Cr is magnetizable.
    """
    if not (tolerance >= 0 and math.isfinite(tolerance)):
        raise ValueError(f"induced moment tolerance must be finite and >= 0; got {tolerance}")
    bad: list[str] = []
    for k, atoms in enumerate(frames):
        directions, _ = moment_pattern(atoms, spec)
        if np.any(np.linalg.norm(directions, axis=1) > 0):
            continue
        largest = float(np.max(np.linalg.norm(labelled_moments(atoms), axis=1), initial=0.0))
        if largest > tolerance:
            bad.append(f"{atoms.info.get('config_id', k)} ({largest:.3g} muB)")
    if bad:
        raise ValueError(
            f"{len(bad)} frame(s) carry DFT moments above {tolerance} muB but no directed "
            f"site, so the induced head would predict zero there: {', '.join(bad[:5])}"
            + (" ..." if len(bad) > 5 else "")
        )


def moment_directions(moments) -> np.ndarray:
    """Unit ``(N, 3)`` directions of requested moments; a zero moment stays zero.

    A moment-size head reads only these: the sizes are its prediction.
    """
    m = moment_vectors(moments)
    size = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, size, out=np.zeros_like(m), where=size > 0)


def moment_pattern(atoms, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """``(directions (N, 3), DFT sizes (N,))`` that train a moment-size head on a frame.

    A site's direction is its starting sign (``STARTING_MOMENTS_ARRAY``, the pattern a policy
    sets at inference), reversed where the SCF converged to the opposite sign with at least
    ``sign_threshold`` muB. A site started at 0 stays at 0. A frame without a starting pattern
    (a non-spin-polarized run, or one written before patterns were stored) takes the DFT
    directions of its magnetizable sites with at least ``sign_threshold`` muB.
    """
    head = moment_head(spec)
    if head is None:
        raise ValueError("the magnetic record has no moment_head")
    m = labelled_moments(atoms)
    size = np.linalg.norm(m, axis=1)
    dft_dir = moment_directions(m)
    strong = size >= head["sign_threshold"]
    start = atoms.arrays.get(STARTING_MOMENTS_ARRAY)
    if start is None:
        allowed = np.isin(atoms.get_chemical_symbols(), spec["magnetizable_elements"])
        return np.where((strong & allowed)[:, None], dft_dir, 0.0), size
    start_dir = moment_directions(np.asarray(start, dtype=float))
    if start_dir.shape != m.shape:
        raise ValueError(
            f"{STARTING_MOMENTS_ARRAY} has shape {np.shape(start)} for {len(atoms)} atoms"
        )
    started = np.linalg.norm(start_dir, axis=1) > 0
    reversed_ = strong & ((start_dir * dft_dir).sum(axis=1) < 0)
    directions = np.where(reversed_[:, None], -start_dir, start_dir)
    return np.where(started[:, None], directions, 0.0), size


def induced_targets(atoms, directions) -> np.ndarray:
    """DFT moment vectors ``(N, 3)`` of the sites without a direction (others zero).

    These train the induced moments of a record with ``induced`` (every element alike).
    """
    m = labelled_moments(atoms)
    undirected = np.linalg.norm(np.asarray(directions, dtype=float), axis=1) == 0
    return np.where(undirected[:, None], m, 0.0)


def _pair_basis(pos, edge_index, edge_shifts, spec: dict):
    """``(sender, receiver, phi [E, num_radial])``: sine Bessel basis times a cosine cutoff.

    ``edge_index`` is ``[2, E]`` (sender, receiver) with ``pos[receiver] - pos[sender] +
    shift`` the edge vector, as in HydraGNN.
    """
    import torch

    sender, receiver = edge_index[0], edge_index[1]
    vec = pos[receiver] - pos[sender] + edge_shifts.to(pos.dtype)
    r = torch.linalg.norm(vec, dim=-1)
    cutoff = spec["cutoff"]
    inside = (r < cutoff).to(pos.dtype)
    # Clamp so an (unexpected) zero-length edge cannot divide by zero.
    r_safe = r.clamp_min(1e-9)
    k = torch.arange(1, spec["num_radial"] + 1, dtype=pos.dtype, device=pos.device)
    bessel = torch.sin(k * math.pi * r_safe.unsqueeze(-1) / cutoff) / r_safe.unsqueeze(-1)
    envelope = 0.5 * (torch.cos(math.pi * r_safe / cutoff) + 1.0) * inside
    return sender, receiver, bessel * envelope.unsqueeze(-1)


def invariant_features(magmom, pos, edge_index, edge_shifts, spec: dict, basis=None):
    """Per-atom invariant scalars ``[N, 1 + num_radial]``: ``|m_i|`` and ``c_i^k``.

    Edges as in :func:`_pair_basis` (``basis``: its result, if already computed). Moments
    are divided by ``moment_scale``.
    """
    import torch

    m = magmom.to(pos.dtype) / spec["moment_scale"]
    sender, receiver, phi = (
        basis if basis is not None else _pair_basis(pos, edge_index, edge_shifts, spec)
    )
    pair = (m[receiver] * m[sender]).sum(-1)
    channels = torch.zeros(m.shape[0], spec["num_radial"], dtype=pos.dtype, device=pos.device)
    channels = channels.index_add(0, receiver, phi * pair.unsqueeze(-1))
    # |m| with a finite gradient at m = 0: training through predicted moments differentiates it.
    squared = (m * m).sum(-1, keepdim=True)
    safe = torch.where(squared > 0, squared, torch.ones_like(squared))
    size = torch.where(squared > 0, safe.sqrt(), torch.zeros_like(squared))
    return torch.cat([size, channels], dim=-1)


def _decoder_target(model):
    return model.model if hasattr(getattr(model, "model", None), "graph_convs") else model


def _magnetic_module(hidden_dim: int, num_layers: int, spec: dict):
    import torch
    import torch.nn as nn

    class MagneticConditioning(nn.Module):
        """Per-layer ``spin_mlp(f) * gate(h)`` residuals; ``spin_mlp(0) == 0``."""

        def __init__(self):
            super().__init__()
            n_in, width = 1 + spec["num_radial"], spec["hidden_dim"]
            self.spin_mlps = nn.ModuleList()
            self.gates = nn.ModuleList()
            for _ in range(num_layers):
                spin = nn.Sequential(
                    nn.Linear(n_in, width, bias=False),
                    nn.SiLU(),
                    nn.Linear(width, hidden_dim, bias=False),
                )
                nn.init.zeros_(spin[-1].weight)
                self.spin_mlps.append(spin)
                self.gates.append(
                    nn.Sequential(
                        nn.Linear(hidden_dim, width), nn.SiLU(), nn.Linear(width, hidden_dim)
                    )
                )
            head = spec.get(MOMENT_HEAD_KEY)
            self.size_head = (
                nn.Sequential(
                    nn.Linear(hidden_dim, head["hidden_dim"]),
                    nn.SiLU(),
                    nn.Linear(head["hidden_dim"], 1),
                )
                if head is not None
                else None
            )
            self.induced_head = None
            if head is not None and head.get(INDUCED_KEY, False):
                self.induced_head = nn.Sequential(
                    nn.Linear(hidden_dim, head["hidden_dim"]),
                    nn.SiLU(),
                    nn.Linear(head["hidden_dim"], spec["num_radial"]),
                )
                # Starts at no induced moment: the undirected sites stay at zero, as before.
                nn.init.zeros_(self.induced_head[-1].weight)
                nn.init.zeros_(self.induced_head[-1].bias)
            self.features = None
            self.final = None
            self.basis = None
            self.directions = None
            self.layer = 0

        def residual(self, h):
            if self.features is None or self.layer >= len(self.spin_mlps):
                raise RuntimeError("magnetic conditioning ran outside a model forward")
            i = self.layer
            self.layer += 1
            out = self.spin_mlps[i](self.features.to(h.dtype)) * self.gates[i](h)
            if self.layer == len(self.spin_mlps):
                self.features = None
                self.final = h + out
            return out

        def head_outputs(self):
            """``(sizes [N] muB, induced [N, 3] muB or None)`` of the last forward.

            ``induced`` is nonzero only on the sites whose input direction is zero.
            """
            if self.size_head is None:
                raise RuntimeError("this magnetic model has no moment-size head")
            if self.final is None:
                raise RuntimeError("moment sizes were read before a model forward")
            final, self.final = self.final, None
            basis, self.basis = self.basis, None
            directions, self.directions = self.directions, None
            sizes = nn.functional.softplus(self.size_head(final).squeeze(-1))
            if self.induced_head is None:
                return sizes, None
            sender, receiver, phi = basis
            coeff = self.induced_head(final)
            weight = (coeff[receiver] * phi.to(coeff.dtype)).sum(-1)
            s = directions.to(coeff.dtype)
            # Sources are the neighbours' predicted moments |m_j| s_j, so a moment that
            # collapses (Cr in FM) induces nothing.
            m = sizes.unsqueeze(-1).to(coeff.dtype) * s
            induced = torch.zeros_like(m).index_add(0, receiver, weight.unsqueeze(-1) * m[sender])
            undirected = (torch.linalg.norm(s, dim=-1, keepdim=True) == 0).to(coeff.dtype)
            return sizes, induced * undirected

        def sizes(self):
            """Moment sizes (muB, ``[N]``) from the last forward's final node features."""
            return self.head_outputs()[0]

    return MagneticConditioning()


def _moment_module(model):
    module = getattr(_decoder_target(model), "magnetic_conditioning", None)
    if module is None or module.size_head is None:
        raise ValueError("the model has no moment-size head")
    return module


def predict_moment_parts(model, data):
    """Pass 1 of a moment-size model: ``data.magmom`` holds the directions.

    Returns ``(sizes [N], induced [N, 3] or None)``; ``induced`` only with an ``induced``
    record. The pass keeps its autograd graph, so forces taken later through the predicted
    moments include ``dE/dm * dm/dr``.
    """
    module = _moment_module(model)
    model(data)
    return module.head_outputs()


def predict_moment_sizes(model, data):
    """Pass 1 of a moment-size model: ``data.magmom`` holds the directions; returns ``[N]``."""
    return predict_moment_parts(model, data)[0]


def evaluate_with_predicted_moments(model, data):
    """Both passes: ``data.magmom`` holds directions; returns ``(model output, moments [N, 3])``.

    ``data.magmom`` is left at the predicted moments ``|m_i| s_i``, plus the induced moments
    of the undirected sites with an ``induced`` record.
    """
    directions = data.magmom
    batch = getattr(data, "batch", None)
    sizes, induced = predict_moment_parts(model, data)
    # HydraGNN sets a missing data.batch to the float data.x * 0, which pass 2 cannot index with.
    data.batch = batch
    moments = sizes.unsqueeze(-1).to(directions.dtype) * directions
    if induced is not None:
        moments = moments + induced.to(directions.dtype)
    data.magmom = moments
    return model(data), data.magmom


class _EmbedWithMoments:
    """``_embedding`` that also computes the invariant moment features for this forward."""

    def __init__(self, target, spec):
        self.target = target
        self.spec = spec

    def __call__(self, data):
        out = type(self.target)._embedding(self.target, data)
        magmom = getattr(data, MAGMOM_ATTR, None)
        if magmom is None:
            raise ValueError(f"a magnetic HydraGNN model needs data.{MAGMOM_ATTR} ([N, 3])")
        if magmom.shape != data.pos.shape:
            raise ValueError(f"data.{MAGMOM_ATTR} has shape {tuple(magmom.shape)}; need [N, 3]")
        module = self.target.magnetic_conditioning
        basis = _pair_basis(data.pos, data.edge_index, data.edge_shifts, self.spec)
        module.features = invariant_features(
            magmom, data.pos, data.edge_index, data.edge_shifts, self.spec, basis=basis
        )
        module.basis = basis
        module.directions = magmom
        module.layer = 0
        return out


class _ConditionWithMoments:
    """Graph conditioning followed by the layer's magnetic residual."""

    def __init__(self, target):
        self.target = target

    def __call__(self, inv_node_feat, batch, data):
        h = type(self.target)._apply_graph_conditioning(self.target, inv_node_feat, batch, data)
        return h + self.target.magnetic_conditioning.residual(h)


def install_magnetic_conditioning(model, spec: dict | None, *, radius: float):
    """Add the magnetic-moment inputs described by ``spec`` (``None``: leave unchanged).

    ``radius`` is the graph radius; the magnetic cutoff may not exceed it, since only
    edges inside it exist.

    The new parameters live in ``magnetic_conditioning``, which ORNL's
    ``message_passing`` freeze does not name, so they train under the ``frozen``
    strategy too. Returns ``model``.
    """
    spec = check_magnetic_spec(spec)
    if spec is None:
        return model
    target = _decoder_target(model)
    if hasattr(target, "magnetic_conditioning"):
        raise ValueError("magnetic conditioning is already installed")
    if spec["cutoff"] > float(radius):
        raise ValueError(f"magnetic cutoff {spec['cutoff']} exceeds the graph radius {radius}")
    reference = next(target.parameters())
    module = _magnetic_module(int(target.hidden_dim), len(target.graph_convs), spec)
    target.magnetic_conditioning = module.to(device=reference.device, dtype=reference.dtype)
    target._embedding = _EmbedWithMoments(target, spec)
    target._apply_graph_conditioning = _ConditionWithMoments(target)
    return model
