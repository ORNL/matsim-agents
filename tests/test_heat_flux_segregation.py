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

"""Unfolded heat flux against a brute-force Hardy sum; segregation profile on EMT."""

from __future__ import annotations

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import FIRE

from matsim_agents.core.seeding import numpy_rng

torch = pytest.importorskip("torch")

from matsim_agents.backends.mlip.heat_flux import (  # noqa: E402
    _V_TO_A_PER_PS,
    check_site_energy_sum,
    heat_flux,
    unfold,
)
from matsim_agents.science.extended_defects.segregation import (  # noqa: E402
    boundary_distance_A,
    segregation_profile,
)

RC = 3.0


def _site_energies(pos, numbers):
    """Two-body LJ-like site energies of an open system, with a smooth cutoff."""
    d = pos[:, None, :] - pos[None, :, :]
    r2 = (d**2).sum(-1) + torch.eye(len(pos), dtype=pos.dtype)
    r = torch.sqrt(r2)
    s = (1.0 - (r / RC) ** 2).clamp(min=0) ** 2
    phi = (4.0 * ((2.3 / r) ** 12 - (2.3 / r) ** 6) * s) * (
        1 - torch.eye(len(pos), dtype=pos.dtype)
    )
    return 0.5 * phi.sum(1)


def _atoms():
    atoms = bulk("Ar", "fcc", a=3.7, cubic=True).repeat(2)
    atoms.rattle(0.05, seed=2)
    MaxwellBoltzmannDistribution(atoms, temperature_K=300, rng=numpy_rng(3, "hf"))
    return atoms


def test_unfold_reaches_the_skin():
    atoms = _atoms()
    pos, idx = unfold(atoms, 2.0)
    assert (idx[: len(atoms)] == np.arange(len(atoms))).all()
    assert len(pos) > len(atoms)


def test_heat_flux_matches_brute_force_hardy_sum():
    atoms = _atoms()
    skin = 2 * RC
    j, total = heat_flux(atoms, _site_energies, skin)
    pos_u, idx = unfold(atoms, skin)
    r = torch.tensor(pos_u, dtype=torch.float64)
    jac = torch.autograd.functional.jacobian(lambda x: _site_energies(x, None)[: len(atoms)], r)
    v = torch.tensor(atoms.get_velocities()[idx] * _V_TO_A_PER_PS)
    dr = r[: len(atoms), None, :] - r[None, :, :]
    j_pot = torch.einsum("ija,ij->a", dr, torch.einsum("ijb,jb->ij", jac, v)).numpy()
    u = _site_energies(r, None)[: len(atoms)].detach().numpy()
    vel = atoms.get_velocities() * _V_TO_A_PER_PS
    masses = atoms.get_masses()
    from ase import units

    k = 0.5 * masses * (vel**2).sum(1) * units._amu * 1e4 / units._e
    expected = ((vel * (k + u)[:, None]).sum(0) + j_pot) / atoms.get_volume()
    assert np.allclose(j, expected, rtol=1e-10, atol=1e-14)
    assert total == pytest.approx(u.sum())


def test_site_energy_sum_needs_the_receptive_field():
    atoms = _atoms()
    pos_u, _ = unfold(atoms, 3 * RC)
    # Periodic reference from a larger unfolding: the sum is converged once skin >= cutoff.
    ref = float(_site_energies(torch.tensor(pos_u), None)[: len(atoms)].sum())
    assert check_site_energy_sum(atoms, _site_energies, RC + 0.1, ref) < 1e-10
    assert check_site_energy_sum(atoms, _site_energies, 0.5, ref) > 1e-4


def test_segregation_profile_on_a_bicrystal():
    from matsim_agents.science.extended_defects.grain_boundaries import (
        build_symmetric_tilt_bicrystal,
    )

    gb = build_symmetric_tilt_bicrystal("Cu", "fcc", 3.61, (1, 0, 0), (0, 1, 2), size=(1, 1, 3))

    def relax(atoms):
        a = atoms.copy()
        a.calc = EMT()
        ok = FIRE(a, logfile=None).run(fmax=0.05, steps=300)
        return a, a.get_potential_energy(), bool(ok)

    d = boundary_distance_A(gb, (0.0, 0.5))
    assert d.max() > 4
    prof = segregation_profile(gb, "Ag", "Cu", (0.0, 0.5), relax, max_distance_A=2.5)
    assert prof.sites and prof.strongest is not None
    # Oversized Ag prefers the open boundary.
    assert prof.strongest.segregation_eV < 0
