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
"""

from __future__ import annotations

import math

import numpy as np

MAGNETIC_FEATURES_KEY = "magnetic_features"
MAGMOM_ATTR = "magmom"
_SPEC_KEYS = ("num_radial", "cutoff", "hidden_dim", "moment_scale")
# Defaults for a new record: radial channels, MLP width, and the moment unit (Bohr magnetons).
DEFAULT_NUM_RADIAL = 8
DEFAULT_HIDDEN_DIM = 64
DEFAULT_MOMENT_SCALE = 1.0


def magnetic_spec(num_radial: int, cutoff: float, hidden_dim: int, moment_scale: float) -> dict:
    """A validated ``magnetic_features`` record (as stored in ``newhead.json``)."""
    spec = {
        "num_radial": int(num_radial),
        "cutoff": float(cutoff),
        "hidden_dim": int(hidden_dim),
        "moment_scale": float(moment_scale),
    }
    if spec["num_radial"] < 1 or spec["hidden_dim"] < 1:
        raise ValueError(f"magnetic num_radial and hidden_dim must be positive; got {spec}")
    if not (spec["cutoff"] > 0 and spec["moment_scale"] > 0):
        raise ValueError(f"magnetic cutoff and moment_scale must be positive; got {spec}")
    return spec


def check_magnetic_spec(spec) -> dict | None:
    """Validate a recorded ``magnetic_features`` value; ``None`` means no magnetic inputs."""
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) != set(_SPEC_KEYS):
        raise ValueError(f"magnetic_features must record exactly {_SPEC_KEYS}; got {spec!r}")
    return magnetic_spec(**spec)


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
    results = getattr(getattr(atoms, "calc", None), "results", None) or {}
    if "magmoms" in results:
        return _checked(atoms, results["magmoms"], "frame magmoms")
    if "magmoms" in atoms.arrays:
        return _checked(atoms, atoms.arrays["magmoms"], "frame magmoms")
    raise ValueError(
        "a magnetic model needs per-atom DFT moments ('magmoms') on every training frame"
    )


def requested_moments(atoms) -> np.ndarray:
    """The moments to evaluate a magnetic model at (``initial_magmoms``), as ``(N, 3)``.

    They must be set explicitly (zeros for a non-magnetic state): ASE reports zeros when
    none are set, which would silently evaluate the non-magnetic surface.
    """
    if "initial_magmoms" not in atoms.arrays:
        raise ValueError(
            "a magnetic HydraGNN model needs atoms.set_initial_magnetic_moments(...) "
            "(zeros for a non-magnetic state)"
        )
    return _checked(atoms, atoms.arrays["initial_magmoms"], "initial_magmoms")


def invariant_features(magmom, pos, edge_index, edge_shifts, spec: dict):
    """Per-atom invariant scalars ``[N, 1 + num_radial]``: ``|m_i|`` and ``c_i^k``.

    ``edge_index`` is ``[2, E]`` (sender, receiver) with ``pos[receiver] - pos[sender] +
    shift`` the edge vector, as in HydraGNN. Moments are divided by ``moment_scale``.
    """
    import torch

    m = magmom.to(pos.dtype) / spec["moment_scale"]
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
    pair = (m[receiver] * m[sender]).sum(-1) * envelope
    channels = torch.zeros(m.shape[0], spec["num_radial"], dtype=pos.dtype, device=pos.device)
    channels = channels.index_add(0, receiver, bessel * pair.unsqueeze(-1))
    return torch.cat([torch.linalg.norm(m, dim=-1, keepdim=True), channels], dim=-1)


def _decoder_target(model):
    return model.model if hasattr(getattr(model, "model", None), "graph_convs") else model


def _magnetic_module(hidden_dim: int, num_layers: int, spec: dict):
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
            self.features = None
            self.layer = 0

        def residual(self, h):
            if self.features is None or self.layer >= len(self.spin_mlps):
                raise RuntimeError("magnetic conditioning ran outside a model forward")
            i = self.layer
            self.layer += 1
            out = self.spin_mlps[i](self.features.to(h.dtype)) * self.gates[i](h)
            if self.layer == len(self.spin_mlps):
                self.features = None
            return out

    return MagneticConditioning()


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
        module.features = invariant_features(
            magmom, data.pos, data.edge_index, data.edge_shifts, self.spec
        )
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
