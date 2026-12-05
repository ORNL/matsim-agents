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

"""Extended defects: sink strengths, surfaces, stacking faults, loops, grain boundaries.

Energetic tests use ASE's EMT copper as a cheap stand-in for an MLIP; the assertions are
physical orderings and internal consistency, not EMT reference values.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.optimize import BFGS

from matsim_agents.science.extended_defects.grain_boundaries import (
    build_symmetric_tilt_bicrystal,
    grain_boundary_energy,
    misorientation_deg,
    tilt_directions,
)
from matsim_agents.science.extended_defects.loops import (
    build_prismatic_loop,
    fit_loop_scaling,
    formation_energy_eV,
)
from matsim_agents.science.extended_defects.sinks import (
    InternalSinks,
    foil_total_sink_strength,
    grain_total_sink_strength,
    sink_strengths,
    sink_terms,
)
from matsim_agents.science.extended_defects.stacking_faults import (
    faulted_cell,
    gamma_line,
    gamma_surface,
    oriented_cubic,
)
from matsim_agents.science.extended_defects.surfaces import build_slab, surface_energy_series

A_CU = 3.59  # close to the EMT copper lattice parameter


def emt_relax(atoms, fmax=0.01, steps=300):
    work = atoms.copy()
    work.calc = EMT()
    opt = BFGS(work, logfile=None)
    ok = opt.run(fmax=fmax, steps=steps)
    return work, float(work.get_potential_energy()), bool(ok)


def emt_bulk_energy():
    b = bulk("Cu", "fcc", a=A_CU)
    b.calc = EMT()
    return float(b.get_potential_energy()) / len(b)


# ── sinks ──────────────────────────────────────────────────────────────────── #


def test_grain_and_foil_limits():
    r, t = 1e-6, 1e-7
    assert grain_total_sink_strength(0.0, r) == pytest.approx(15 / r**2)
    assert grain_total_sink_strength(1e-6 / r**2, r) == pytest.approx(15 / r**2, rel=1e-5)
    k2 = 1e16
    strong = grain_total_sink_strength(k2, 1e-5)
    assert strong == pytest.approx(k2 + 3 * math.sqrt(k2) / 1e-5, rel=1e-3)
    assert foil_total_sink_strength(0.0, t) == pytest.approx(12 / t**2)
    assert foil_total_sink_strength(1e-8 / t**2, t) == pytest.approx(12 / t**2, rel=1e-6)
    # Continuity across the series / closed-form switch.
    x = 1e-2
    k = x / r
    assert grain_total_sink_strength((k * 0.999) ** 2, r) == pytest.approx(
        grain_total_sink_strength((k * 1.001) ** 2, r), rel=1e-4
    )


def test_breakdown_and_cluster_dynamics_terms():
    with pytest.raises(ValueError, match="dislocation_bias is required"):
        InternalSinks(dislocation_density_m2=1e14)
    with pytest.raises(ValueError, match="loop_bias is required"):
        InternalSinks(loop_radius_m=1e-9, loop_density_m3=1e23)
    s = InternalSinks(
        dislocation_density_m2=1e14,
        dislocation_bias=1.2,
        cavity_radius_m=1e-9,
        cavity_density_m3=1e23,
    )
    b = sink_strengths(s, grain_radius_m=5e-6)
    assert b.dislocations_m2 == pytest.approx(1.2e14)
    assert b.cavities_m2 == pytest.approx(4 * math.pi * 1e-9 * 1e23)
    assert b.total_m2 > b.internal_m2 and b.boundary == "grain_boundary"
    terms = sink_terms("I1", 1e-9, b, basis="fixture microstructure")
    assert {t.sink for t in terms} == {"dislocations", "cavities", "grain_boundary"}
    assert sum(t.rate_per_s for t in terms) == pytest.approx(1e-9 * b.total_m2)
    with pytest.raises(ValueError):
        sink_strengths(s, grain_radius_m=1e-6, foil_thickness_m=1e-7)


# ── surfaces ───────────────────────────────────────────────────────────────── #


def test_surface_energy_fit_agrees_and_orders_facets():
    # Miller indices refer to the given cell: use the conventional cubic cell.
    b = bulk("Cu", "fcc", a=A_CU, cubic=True)
    e_bulk = emt_bulk_energy()
    s111 = surface_energy_series(b, (1, 1, 1), [3, 4, 5, 6], emt_relax, e_bulk)
    s100 = surface_energy_series(b, (1, 0, 0), [3, 4, 5, 6], emt_relax, e_bulk)
    assert s111.converged, s111.problems
    assert s100.converged, s100.problems
    assert 0 < s111.gamma_fit_J_m2 < s100.gamma_fit_J_m2
    assert s111.bulk_energy_fit_eV_atom == pytest.approx(e_bulk, abs=2e-3)


def test_surface_inconsistent_bulk_reference_is_flagged():
    b = bulk("Cu", "fcc", a=A_CU)
    res = surface_energy_series(b, (1, 1, 1), [3, 4, 5], emt_relax, emt_bulk_energy() + 0.02)
    assert not res.converged
    assert any("disagree" in p or "fitted bulk energy" in p for p in res.problems)


def test_slab_validation():
    b = bulk("Cu", "fcc", a=A_CU)
    with pytest.raises(ValueError):
        build_slab(b, (1, 1, 1), 1, 15.0)
    with pytest.raises(ValueError):
        build_slab(b, (1, 1, 1), 4, 4.0)
    slab = build_slab(b, (1, 1, 1), 6, 15.0, fix_central_layers=2)
    assert len(slab.constraints[0].index) == 2 * len(slab) // 6


def test_slab_with_inequivalent_faces_is_refused():
    # B2 (001): stoichiometric, but one face is Cs and the other Cl.
    b2 = bulk("CsCl", "cesiumchloride", a=4.12)
    assert sorted(b2.get_chemical_symbols()) == ["Cl", "Cs"]
    with pytest.raises(ValueError, match="not equivalent"):
        surface_energy_series(b2, (0, 0, 1), [3, 4, 5], emt_relax, 0.0)


# ── stacking faults ───────────────────────────────────────────────────────── #


@pytest.mark.parametrize("failing", [(0, 0), (1, 1)])
def test_gamma_surface_refuses_unconverged_points(failing):
    cell = oriented_cubic("Cu", "fcc", A_CU, [[1, -1, 0], [1, 1, -2], [1, 1, 1]], (1, 1, 3))
    calls = {"n": 0}

    def relax(atoms):
        i, j = divmod(calls["n"], 2)
        calls["n"] += 1
        return atoms, float(i + j), (i, j) != failing

    with pytest.raises(RuntimeError, match=rf"\({failing[0]}, {failing[1]}\)") as err:
        gamma_surface(cell, relax, n_a=2, n_b=2)
    assert ("reference" in str(err.value)) == (failing == (0, 0))


def test_fcc_intrinsic_stacking_fault_along_112():
    cell = oriented_cubic("Cu", "fcc", A_CU, [[1, -1, 0], [1, 1, -2], [1, 1, 1]], (1, 1, 3))
    translation = A_CU * math.sqrt(6) / 2  # a/2 <112>: three Shockley partials
    line = gamma_line(cell, (0.0, translation), emt_relax, n_points=13)
    assert line.converged, line.problems
    assert line.stable_faults, "the intrinsic stacking fault should be a local minimum"
    isf = line.stable_faults[0]
    assert isf.fraction == pytest.approx(1 / 3, abs=1e-9)
    # EMT makes hcp and fcc nearly degenerate: its ISF is ~0 (slightly negative for Cu).
    assert abs(isf.gamma_J_m2) < 0.02 < line.unstable_J_m2
    # The atop stacking at two partials is the unstable maximum on this path.
    assert line.unstable_fraction == pytest.approx(2 / 3, abs=1e-9)


def test_faulted_cell_requires_plane_aligned_cell():
    b = bulk("Cu", "fcc", a=A_CU)  # primitive cell: c has in-plane components
    with pytest.raises(ValueError):
        faulted_cell(b, (0.1, 0.0))
    with pytest.raises(ValueError):
        oriented_cubic("Cu", "fcc", A_CU, [[1, 0, 0], [1, 1, 0], [0, 0, 1]], (1, 1, 1))


# ── loops ─────────────────────────────────────────────────────────────────── #


def test_bcc_half_111_loop_construction_counts():
    host = bulk("Fe", "bcc", a=2.87, cubic=True).repeat(8)
    host.arrays.pop("initial_magmoms")  # ASE default moments are not declared moments
    b = 2.87 / 2 * np.array([1.0, 1.0, 1.0])
    vac = build_prismatic_loop(host, b, 4.5, "vacancy")
    sia = build_prismatic_loop(host, b, 4.5, "interstitial")
    assert vac.n_defects == sia.n_defects > 3
    assert len(vac.atoms) == len(host) - vac.n_defects
    assert len(sia.atoms) == len(host) + sia.n_defects
    with pytest.raises(ValueError):
        build_prismatic_loop(host, 2 * b, 4.5, "interstitial")  # not the column period


def test_interstitial_column_straddling_the_boundary_is_filled_at_its_own_midpoint():
    # SC column at z = 0, 3, 6, 9 in a 12 A cell; centre 11.5 lies between 9 and the image
    # of 0 (at 12). The new atom belongs at 10.5, not at the wrapped average (9 + 0) / 2.
    from ase import Atoms

    a = 3.0
    host = Atoms("Cu", positions=[[0, 0, 0]], cell=[a, a, a], pbc=True).repeat((5, 5, 4))
    centre = np.array([0.0, 0.0, 11.5])
    loop = build_prismatic_loop(
        host, [0, 0, a], 0.5, "interstitial", center_A=centre, min_separation_A=1.0
    )
    assert loop.n_defects == 1
    z = loop.atoms.positions[loop.inserted_indices[0]]
    assert z == pytest.approx([0.0, 0.0, 10.5], abs=1e-9)


def test_fcc_loop_formation_energy_is_positive_after_relaxation():
    host = bulk("Cu", "fcc", a=A_CU, cubic=True).repeat(5)
    host.calc = EMT()
    e_perfect = float(host.get_potential_energy())
    b = A_CU / 2 * np.array([1.0, 1.0, 0.0])
    loop = build_prismatic_loop(host, b, 3.0, "vacancy")
    _, energy, ok = emt_relax(loop.atoms, fmax=0.05, steps=200)
    ef = formation_energy_eV(energy, len(loop.atoms), e_perfect, len(host))
    assert ok and ef > 0
    # Formation energy per vacancy below the isolated-vacancy energy times n: clustering binds.
    vacancy = host.copy()
    del vacancy[0]
    _, e_v, _ = emt_relax(vacancy, fmax=0.05)
    ef1 = formation_energy_eV(e_v, len(vacancy), e_perfect, len(host))
    assert ef < loop.n_defects * ef1


def test_loop_scaling_fit_recovers_continuum_form():
    sizes = [7, 13, 19, 37, 61, 91]
    a, b, c = 0.2, 1.1, 0.8
    e = [a * n + b * math.sqrt(n) * math.log(n) + c * math.sqrt(n) for n in sizes]
    fit = fit_loop_scaling(sizes, e)
    assert (fit.a_eV, fit.b_eV, fit.c_eV) == pytest.approx((a, b, c), rel=1e-8)
    assert fit.binding_energy_eV(50, 1.5) == pytest.approx(fit.predict(49) + 1.5 - fit.predict(50))
    assert fit_loop_scaling([1, 2, 3, 4], [1, 2, 3, 4]).problems


# ── grain boundaries ──────────────────────────────────────────────────────── #


def test_tilt_geometry():
    assert tilt_directions([0, 0, 1], [3, 1, 0]) == [[0, 0, 1], [1, -3, 0], [3, 1, 0]]
    assert misorientation_deg([0, 0, 1], [3, 1, 0]) == pytest.approx(36.87, abs=0.01)
    assert misorientation_deg([0, 0, 1], [5, 1, 0]) == pytest.approx(22.62, abs=0.01)
    # Sigma-3 (112)[1-10] is the 70.53 degree tilt; (11-2)[111] is a 60 degree tilt.
    assert misorientation_deg([1, -1, 0], [1, 1, 2]) == pytest.approx(70.53, abs=0.01)
    assert misorientation_deg([1, 1, 1], [1, 1, -2]) == pytest.approx(60.0, abs=0.01)
    # No cube plane contains [111], and (1-10) is a mirror plane: there is no boundary.
    for axis, normal in (([1, 1, 1], [1, -1, 0]), ([0, 0, 1], [1, 1, 0])):
        with pytest.raises(ValueError, match="mirror plane"):
            misorientation_deg(axis, normal)
    with pytest.raises(ValueError):
        tilt_directions([1, 0, 0], [1, 1, 0])


def test_sigma5_tilt_bicrystal_and_energy():
    bc = build_symmetric_tilt_bicrystal("Cu", "fcc", A_CU, [0, 0, 1], [3, 1, 0], size=(1, 1, 2))
    d = bc.get_all_distances(mic=True)
    np.fill_diagonal(d, np.inf)
    assert d.min() > 0.4 * A_CU / math.sqrt(2)
    res = grain_boundary_energy(
        "Cu",
        "fcc",
        A_CU,
        [0, 0, 1],
        [3, 1, 0],
        lambda a: emt_relax(a, fmax=0.05, steps=300),
        emt_bulk_energy(),
        size=(1, 1, 2),
        n_shift=(2, 2),
        overlap_fractions=(0.4,),
    )
    assert len(res.trials) == 4
    assert 0.2 < res.best.gamma_J_m2 < 2.0
    assert res.best.gamma_J_m2 == min(t.gamma_J_m2 for t in res.trials if t.converged)


def _interface_environments(atoms, nn, window):
    """Per-interface multisets of (distance to the interface, sorted neighbour distances)."""
    from ase.neighborlist import neighbor_list

    height = float(atoms.cell[2, 2]) / 2
    i, d = neighbor_list("id", atoms, 1.6 * nn)
    shells = [tuple(sorted(np.round(d[i == k], 3))) for k in range(len(atoms))]
    out = {}
    for name, plane in (("internal", height), ("periodic", 0.0)):
        dz = np.mod(atoms.positions[:, 2] - plane + height, 2 * height) - height
        out[name] = sorted(
            (round(abs(float(z)), 3), shells[k]) for k, z in enumerate(dz) if abs(z) < window
        )
    return out


@pytest.mark.parametrize(
    ("lattice", "a"), [("sc", 2.5), ("bcc", 3.17), ("fcc", A_CU)], ids=["sc", "bcc", "fcc"]
)
def test_both_tilt_boundaries_are_equivalent(lattice, a):
    from matsim_agents.science.extended_defects.grain_boundaries import (
        nearest_neighbour_distance_A,
    )

    nn = nearest_neighbour_distance_A(lattice, a)
    build = lambda shift: build_symmetric_tilt_bicrystal(  # noqa: E731
        "W", lattice, a, [0, 0, 1], [3, 1, 0], size=(1, 1, 4), shift_A=shift
    )
    window = 1.5 * nn
    zero = _interface_environments(build((0.0, 0.0)), nn, window)
    assert zero["internal"] and zero["internal"] == zero["periodic"]
    # No atom on either mirror plane: the nearest planes sit one half-gap away.
    assert min(e[0] for e in zero["internal"]) > 0.1
    # With an in-plane shift the second boundary is the first at the opposite shift.
    shift = (0.3 * a, 0.2 * a)
    plus = _interface_environments(build(shift), nn, window)
    minus = _interface_environments(build((-shift[0], -shift[1])), nn, window)
    assert plus["periodic"] == minus["internal"]
