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

"""Heat flux of a semi-local (message-passing) potential from site energies.

The periodic cell is *unfolded*: every image atom within ``skin`` of the cell is added to an open
(non-periodic) system, with ``skin`` at least the receptive field (message-passing layers x
cutoff), so each cell atom's site energy ``U_i`` sees its full environment (Langer et al.,
PRB 108, L100302, 2023). With ``U = sum_{i in cell} U_i`` and ``W = sum_{i in cell} r_i U_i``,
one forward and four backward passes give the Hardy potential flux exactly:

    J_pot = sum_{i in cell} sum_{j in unfolded} (r_i - r_j) (dU_i/dr_j . v_j)
          = sum_j (dW/dr_j . v_j)  -  sum_j r_j (dU/dr_j . v_j)

Total flux ``J = sum_i v_i (K_i + U_i) + J_pot``, divided by the cell volume. ``U_i`` excludes
any per-species constant baseline. For diffusing multicomponent systems the convective part
depends on that gauge and the mass-flux correction of Bertossa et al. (PRL 122, 255901) is
needed; ``mobile_species_warning`` flags it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from ase import Atoms, units

SiteEnergyFn = Callable[[Any, np.ndarray], Any]
"""``(positions tensor (M, 3) requiring grad, atomic numbers (M,)) -> site energies (M,)``
of an open system; only the first ``N`` (the cell atoms) are used."""

# ASE velocity (A per ASE time unit) -> A/ps
_V_TO_A_PER_PS = 1000.0 * units.fs


def unfold(atoms: Atoms, skin_A: float) -> tuple[np.ndarray, np.ndarray]:
    """Positions ``(M, 3)`` of the wrapped cell atoms followed by every image within ``skin_A``
    of the cell, and the index of the original atom for each."""
    if not atoms.pbc.all():
        raise ValueError("unfolding needs a fully periodic cell")
    cell = atoms.cell.array
    frac = atoms.get_scaled_positions(wrap=True)
    heights = atoms.get_volume() / np.linalg.norm(
        np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1
    )
    reach = skin_A / heights
    n = np.ceil(reach).astype(int)
    shifts = np.array([s for s in np.ndindex(*(2 * n + 1)) if any(np.asarray(s) - n)]) - n
    pos = [frac @ cell]
    idx = [np.arange(len(atoms))]
    for s in shifts:
        f = frac + s
        keep = np.all((f > -reach) & (f < 1 + reach), axis=1)
        if keep.any():
            pos.append(f[keep] @ cell)
            idx.append(np.flatnonzero(keep))
    return np.concatenate(pos), np.concatenate(idx)


def heat_flux(
    atoms: Atoms,
    site_energy_fn: SiteEnergyFn,
    skin_A: float,
    *,
    dtype: Any = None,
    device: Any = None,
) -> tuple[np.ndarray, float]:
    """Heat flux ``J / V`` in eV/(A^2 ps) for ``atoms`` with velocities, and ``sum_i U_i``."""
    import torch

    dtype = dtype or torch.float64
    n = len(atoms)
    pos_u, idx = unfold(atoms, skin_A)
    vel = atoms.get_velocities() * _V_TO_A_PER_PS
    v_u = torch.as_tensor(vel[idx], dtype=dtype, device=device)
    r = torch.as_tensor(pos_u, dtype=dtype, device=device).requires_grad_(True)
    site = site_energy_fn(r, atoms.numbers[idx])[:n]
    total = site.sum()
    weighted = (r[:n].detach() * site[:, None]).sum(dim=0)
    g = torch.autograd.grad(total, r, retain_graph=True)[0]
    j_pot = -(r.detach() * (g * v_u).sum(dim=1, keepdim=True)).sum(dim=0)
    for a in range(3):
        ga = torch.autograd.grad(weighted[a], r, retain_graph=a < 2)[0]
        j_pot[a] = j_pot[a] + (ga * v_u).sum()
    masses = atoms.get_masses()
    # 0.5 m v^2 in eV with v in A/ps: amu A^2/ps^2 -> eV.
    kinetic = 0.5 * masses * (vel**2).sum(axis=1) * units._amu * 1e4 / units._e
    e_i = kinetic + site.detach().cpu().numpy()
    j = (vel * e_i[:, None]).sum(axis=0) + j_pot.detach().cpu().numpy()
    return j / atoms.get_volume(), float(total.detach())


def mobile_species_warning(msd_A2: dict[str, float], threshold_A2: float = 1.0) -> str | None:
    """Warn when any species diffuses: the convective term then needs the mass-flux correction."""
    mobile = sorted(s for s, v in msd_A2.items() if v > threshold_A2)
    if not mobile:
        return None
    return (
        f"{', '.join(mobile)} diffuse (MSD > {threshold_A2} A^2): the Green-Kubo conductivity "
        "of a multicomponent conductor needs the Bertossa mass-flux correction"
    )


def hydragnn_site_energy_fn(calculator: Any) -> SiteEnergyFn:
    """Site energies from a node-sum HydraGNN calculator on an open graph (branch-7 derived)."""
    import torch
    from hydragnn.preprocess.graph_samples_checks_and_updates import get_radius_graph_pbc
    from torch_geometric.data import Data

    inner = calculator
    if getattr(calculator, "energy_readout", None) != "node_sum":
        raise ValueError(
            "site energies need a node_sum HydraGNN head (finetune_hydragnn_newhead with "
            "energy_readout node_sum); a graph readout has no per-atom energy"
        )
    if getattr(calculator, "is_magnetic", False):
        raise ValueError("heat flux of a magnetic HydraGNN model is not supported")
    model, dtype, device = inner.model, inner.param_dtype, inner.torch_device
    graph = get_radius_graph_pbc(radius=inner.radius, max_neighbours=inner.max_neighbours)

    def site_energies(pos: Any, numbers: np.ndarray) -> Any:
        z = np.asarray(numbers, dtype=np.int64)
        hist, _ = np.histogram(z, bins=range(1, 120))
        big = 10 * (float(pos.detach().abs().max()) + inner.radius)
        data = Data(
            x=torch.tensor(z, dtype=dtype).unsqueeze(1),
            atomic_numbers=torch.tensor(z, dtype=torch.long),
            pos=pos.detach().to(dtype),
            chemical_composition=torch.tensor(hist, dtype=torch.float32).unsqueeze(1),
            graph_attr=inner.graph_attr.clone(),
            natoms=torch.tensor([len(z)], dtype=torch.long),
            cell=torch.eye(3, dtype=dtype) * big,
            pbc=torch.tensor([False, False, False]),
        )
        data = graph(data).to(device)
        data.pos = pos.to(device=device, dtype=dtype)
        data.batch = torch.zeros(len(z), dtype=torch.long, device=device)
        out = model(data)
        out = out[0] if isinstance(out, list | tuple) else out
        return (out[:, 0] if out.dim() == 2 else out).to(pos.dtype)

    return site_energies


def check_site_energy_sum(
    atoms: Atoms, site_energy_fn: SiteEnergyFn, skin_A: float, periodic_energy_eV: float
) -> float:
    """``|sum_i U_i - E_periodic| / N`` in eV/atom, with ``E_periodic`` in the same gauge as
    ``U_i`` (no elemental baseline). Large means the skin is short of the receptive field or
    the open graph differs from the periodic one (neighbour-cap ties)."""
    probe = atoms.copy()
    probe.set_velocities(np.zeros((len(atoms), 3)))
    _, total = heat_flux(probe, site_energy_fn, skin_A)
    return abs(total - periodic_energy_eV) / len(atoms)


__all__ = [
    "SiteEnergyFn",
    "check_site_energy_sum",
    "heat_flux",
    "hydragnn_site_energy_fn",
    "mobile_species_warning",
    "unfold",
]
