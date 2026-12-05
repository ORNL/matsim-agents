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

"""Structure edits keep or refuse per-site starting moments; they never default to 0."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import matsim_agents
from matsim_agents.backends.mlip.hydragnn_magnetic import requested_moments
from matsim_agents.core.site_moments import MagneticMomentsError, extend_with_moments
from matsim_agents.science.defects.bcc import (
    generate_bcc_interstitial,
    generate_crowdion,
    generate_dumbbell_interstitial,
    generate_frenkel_pair,
)
from matsim_agents.science.defects.gas import (
    GasComplexSpec,
    GasDefectError,
    GasPlacement,
    generate_gas_complex,
)
from matsim_agents.science.extended_defects.loops import build_prismatic_loop

A = 2.87


def _host(moments: bool) -> Atoms:
    atoms = bulk("Fe", "bcc", a=A, cubic=True).repeat(4)
    atoms.arrays.pop("initial_magmoms", None)
    if moments:
        atoms.set_initial_magnetic_moments([2.2] * len(atoms))
    return atoms


def _moments(atoms: Atoms) -> np.ndarray:
    return atoms.get_initial_magnetic_moments()


def test_extend_refuses_to_default_to_zero():
    atoms = _host(True)
    with pytest.raises(MagneticMomentsError, match="inserted"):
        extend_with_moments(atoms, Atoms("Cr", positions=[[0.1, 0.1, 0.1]]))
    assert len(atoms) == 128


def test_extend_applies_scalar_and_per_atom_moments():
    atoms = _host(True)
    new = Atoms("Cr2", positions=[[0.1, 0.1, 0.1], [1.0, 1.0, 1.0]])
    extend_with_moments(atoms, new, -1.5)
    assert _moments(atoms)[-2:].tolist() == [-1.5, -1.5]
    extend_with_moments(atoms, new, [1.0, 0.0])
    assert _moments(atoms)[-2:].tolist() == [1.0, 0.0]
    assert (_moments(atoms)[:128] == 2.2).all()


def test_extend_with_vector_moments():
    atoms = _host(False)
    atoms.set_initial_magnetic_moments(np.tile([0.0, 0.0, 2.2], (len(atoms), 1)))
    extend_with_moments(atoms, Atoms("Cr", positions=[[0.1, 0.1, 0.1]]), [0.0, 0.0, -1.0])
    assert atoms.arrays["initial_magmoms"][-1].tolist() == [0.0, 0.0, -1.0]


def test_extend_rejects_nonfinite_and_misshapen_moments():
    atoms = _host(True)
    new = Atoms("Cr", positions=[[0.1, 0.1, 0.1]])
    with pytest.raises(ValueError, match="finite"):
        extend_with_moments(atoms, new, float("nan"))
    with pytest.raises(ValueError, match="shape"):
        extend_with_moments(atoms, new, [1.0, 2.0])


def test_nonmagnetic_parent_is_unchanged_and_refuses_a_stray_moment():
    atoms = _host(False)
    extend_with_moments(atoms, Atoms("Cr", positions=[[0.1, 0.1, 0.1]]))
    assert len(atoms) == 129 and "initial_magmoms" not in atoms.arrays
    with pytest.raises(MagneticMomentsError, match="no per-site"):
        extend_with_moments(atoms, Atoms("Cr", positions=[[0.2, 0.2, 0.2]]), 1.0)


def test_magnetic_error_is_a_value_error():
    assert issubclass(MagneticMomentsError, ValueError)


def test_requested_moments_raises_the_shared_error():
    import matsim_agents.backends.mlip.hydragnn_magnetic as module

    assert module.MagneticMomentsError is MagneticMomentsError
    assert callable(requested_moments)


@pytest.mark.parametrize(
    "build",
    [
        lambda p, m: generate_bcc_interstitial(
            p, "p", 0, "Cr", "tetrahedral", A, inserted_moment=m
        ),
        lambda p, m: generate_dumbbell_interstitial(p, "p", 0, "Cr", "110", A, inserted_moment=m),
        lambda p, m: generate_crowdion(p, "p", 0, "Cr", A, inserted_moment=m),
    ],
    ids=["bcc", "dumbbell", "crowdion"],
)
def test_interstitial_generators_set_the_inserted_moment(build):
    parent = _host(True)
    atoms, config = build(parent, -1.5)
    assert len(atoms) == len(parent) + 1
    assert _moments(atoms)[-1] == -1.5
    assert (_moments(atoms)[:-1][atoms.get_array("atom_id")[:-1] < 128] == 2.2).all()
    with pytest.raises(MagneticMomentsError):
        build(parent, None)
    with pytest.raises(MagneticMomentsError):
        build(_host(False), -1.5)
    plain, _ = build(_host(False), None)
    assert "initial_magmoms" not in plain.arrays


def test_frenkel_pair_keeps_the_moment_of_the_moved_atom():
    parent = _host(True)
    atoms, config = generate_frenkel_pair(parent, "p", 5, 0, A)
    assert len(atoms) == len(parent)
    assert (_moments(atoms) == 2.2).all()


def test_gas_complex_needs_a_moment_for_every_gas_atom_on_a_magnetic_parent():
    parent = _host(True)

    def spec(moment):
        return GasComplexSpec(
            vacancy_sites=(3,),
            gas=(GasPlacement(species="He", placement="vacancy", anchor_site=3, moment=moment),),
            lattice_parameter=A,
        )

    atoms, config = generate_gas_complex(parent, "p", spec(0.0))
    assert len(atoms) == len(parent)
    assert _moments(atoms)[-1] == 0.0 and (_moments(atoms)[:-1] == 2.2).all()
    with pytest.raises(GasDefectError, match="moment"):
        generate_gas_complex(parent, "p", spec(None))
    with pytest.raises(GasDefectError, match="no initial_magmoms"):
        generate_gas_complex(_host(False), "p", spec(0.0))
    plain, _ = generate_gas_complex(_host(False), "p", spec(None))
    assert "initial_magmoms" not in plain.arrays


def test_interstitial_loop_sets_the_inserted_moment():
    host = _host(True).repeat(2)
    b = A / 2 * np.array([1.0, 1.0, 1.0])
    loop = build_prismatic_loop(host, b, 4.5, "interstitial", inserted_moment=-1.0)
    moments = _moments(loop.atoms)
    assert (moments[loop.inserted_indices] == -1.0).all()
    assert np.delete(moments, loop.inserted_indices).tolist() == [2.2] * len(host)
    with pytest.raises(MagneticMomentsError):
        build_prismatic_loop(host, b, 4.5, "interstitial")
    vacancy = build_prismatic_loop(host, b, 4.5, "vacancy")
    assert (_moments(vacancy.atoms) == 2.2).all()


def test_without_default_moments_removes_ase_defaults():
    from ase.build import bulk as ase_bulk

    from matsim_agents.core.site_moments import without_default_moments

    atoms = ase_bulk("Fe", "bcc", a=A, cubic=True)
    assert "initial_magmoms" in atoms.arrays
    assert without_default_moments(atoms) is atoms
    assert "initial_magmoms" not in atoms.arrays


def test_cubic_cell_carries_no_ase_default_moments():
    from matsim_agents.workflows.materials_properties.config import MaterialSpec
    from matsim_agents.workflows.materials_properties.equilibrium import cubic_cell

    material = MaterialSpec(symbol="Fe", lattice="bcc", lattice_parameter_A=A)
    assert "initial_magmoms" not in cubic_cell(material, A).arrays


def test_model_calls_stop_on_a_moment_refusal_instead_of_scoring_nan():
    from ase.calculators.calculator import Calculator

    from matsim_agents.workflows.materials_properties.calculators import ModelCalls
    from matsim_agents.workflows.materials_properties.config import RelaxSettings

    class Refuses(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=()):
            raise MagneticMomentsError("no moments")

    calls = ModelCalls(Refuses, RelaxSettings(fmax_eV_A=0.01, max_steps=5, optimizer="FIRE"))
    atoms = _host(False)
    with pytest.raises(MagneticMomentsError):
        calls.energy(atoms)
    with pytest.raises(MagneticMomentsError):
        calls.forces(atoms)
    with pytest.raises(MagneticMomentsError):
        calls.relax(atoms)
    assert calls.failures == 0


def test_species_swap_refuses_to_keep_the_replaced_moment():
    from matsim_agents.core.site_moments import set_species_with_moments

    atoms = _host(True)
    symbols = atoms.get_chemical_symbols()
    symbols[3] = "Cr"
    with pytest.raises(MagneticMomentsError, match=r"\['Cr'\]"):
        set_species_with_moments(atoms, symbols)
    assert atoms.get_chemical_symbols()[3] == "Fe"
    set_species_with_moments(atoms, symbols, {"Cr": -0.5})
    assert atoms.get_chemical_symbols()[3] == "Cr"
    assert _moments(atoms)[3] == -0.5
    assert (np.delete(_moments(atoms), 3) == 2.2).all()


def test_species_swap_without_site_moments_only_changes_species():
    from matsim_agents.core.site_moments import set_species_with_moments

    atoms = _host(False)
    set_species_with_moments(atoms, ["Cr"] * len(atoms))
    assert set(atoms.get_chemical_symbols()) == {"Cr"}
    assert "initial_magmoms" not in atoms.arrays
    with pytest.raises(MagneticMomentsError, match="no per-site"):
        set_species_with_moments(atoms, ["Fe"] * len(atoms), {"Fe": 2.2})


def test_species_swap_checks_vector_moment_shape():
    from matsim_agents.core.site_moments import set_species_with_moments

    atoms = _host(False)
    atoms.set_initial_magnetic_moments(np.tile([0.0, 0.0, 2.2], (len(atoms), 1)))
    symbols = ["Cr"] + atoms.get_chemical_symbols()[1:]
    with pytest.raises(ValueError, match="shape"):
        set_species_with_moments(atoms, symbols, {"Cr": -0.5})
    set_species_with_moments(atoms, symbols, {"Cr": [0.0, 0.0, -0.5]})
    np.testing.assert_allclose(_moments(atoms)[0], [0.0, 0.0, -0.5])


def test_substitution_paths_refuse_a_magnetic_host():
    from matsim_agents.science.cascade.protocol import _substitute_daughter
    from matsim_agents.workflows.materials_properties.alloy_stage import random_occupation

    host = _host(True)
    with pytest.raises(MagneticMomentsError):
        random_occupation(host, ["Fe", "Cr"], [0.5, 0.5], np.random.default_rng(0))
    alloy = random_occupation(_host(False), ["Fe", "Cr"], [0.5, 0.5], np.random.default_rng(0))
    assert set(alloy.get_chemical_symbols()) == {"Fe", "Cr"}
    event = SimpleNamespace(site_index=0, recoil_species=SimpleNamespace(element="Cr"))
    with pytest.raises(MagneticMomentsError):
        _substitute_daughter(host, event)


# Files that call ASE species setters directly, and why each keeps per-site moments right.
RAW_SPECIES_SWAPS = {
    "core/site_moments.py": "the checked helpers themselves",
    "science/alloy_thermo/monte_carlo.py": "calculator-free copy used only to measure SRO",
    "science/structures/alloy_ensemble.py": "occupies a fresh placeholder lattice",
    "science/structures/alloys.py": "generate_alloy occupies a fresh placeholder lattice",
    "workflows/exploration/demo.py": "cell built without default moments",
    "workflows/radiation/cascade_study.py": "cell built without default moments",
}
RAW_SWAP = re.compile(
    r"set_chemical_symbols\(|set_atomic_numbers\(|\.(symbols|numbers)\[[^\]]*\]\s*=[^=]"
    r"|\.(symbol|number)\s*=[^=]"
)


def test_raw_species_swaps_are_allowlisted():
    root = Path(matsim_agents.__file__).parent
    found = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*.py")
        if RAW_SWAP.search(path.read_text(encoding="utf-8"))
    }
    assert found - RAW_SPECIES_SWAPS.keys() == set(), "use set_species_with_moments"
    assert RAW_SPECIES_SWAPS.keys() - found == set(), "stale allowlist entry"


def _magnetic_alloy() -> Atoms:
    from matsim_agents.core.site_moments import set_species_with_moments

    atoms = _host(True)
    atoms.arrays["atom_id"] = np.arange(len(atoms))
    symbols = atoms.get_chemical_symbols()
    for i in range(0, len(atoms), 4):
        symbols[i] = "Cr"
    set_species_with_moments(atoms, symbols, {"Cr": -0.5})
    return atoms


def _transmute(atoms):
    from matsim_agents.science.irradiation.transmutation import (
        TransmutationScenario,
        apply_transmutation,
    )

    scenario = TransmutationScenario(
        scenario_id="s",
        parent_alloy_id="p",
        exposure_scenario="synthetic-illustration",
        host="Fe",
        products={"Mn": 1},
        seed=1,
    )
    return apply_transmutation(atoms, "p", scenario, lattice_parameter=A)[0]


def _targeted_sro(atoms):
    from matsim_agents.science.structures.alloys import SROTarget, generate_targeted_sro

    target = [SROTarget(shell=1, pair=("Cr", "Fe"), alpha=-0.2)]
    return generate_targeted_sro(atoms, A, target, seed=1, max_attempts=50).atoms


def _qualification_alloy(atoms):
    from matsim_agents.workflows.qualification_cells import AlloySpec, _alloy

    return _alloy(atoms, AlloySpec(name="x", fractions={"Mn": 0.25}), 0, 0)


def _hamiltonian(atoms):
    from matsim_agents.science.alloy_thermo.hamiltonians import CalculatorHamiltonian

    seen = []
    ham = CalculatorHamiltonian(atoms, ("Fe", "Cr"), lambda a: (seen.append(a) or 0.0, True))
    index = (np.arange(len(atoms)) % 2).astype(int)
    ham._evaluate(index)
    return seen[0]


def _monte_carlo(atoms):
    from matsim_agents.science.alloy_thermo.monte_carlo import MCResult

    symbols = ["Cr" if i % 2 else "Fe" for i in range(len(atoms))]
    return MCResult.model_construct(final_symbols=symbols).final_atoms(atoms)


def _random_occupation(atoms):
    from matsim_agents.workflows.materials_properties.alloy_stage import random_occupation

    return random_occupation(atoms, ["Fe", "Cr"], [0.5, 0.5], np.random.default_rng(0))


def _daughter(atoms):
    from matsim_agents.science.cascade.protocol import _substitute_daughter

    out = atoms.copy()
    _substitute_daughter(
        out, SimpleNamespace(site_index=1, recoil_species=SimpleNamespace(element="Mn"))
    )
    return out


SPECIES_EDITS = [
    _transmute,
    _targeted_sro,
    _qualification_alloy,
    _hamiltonian,
    _monte_carlo,
    _random_occupation,
    _daughter,
]


@pytest.mark.parametrize("edit", SPECIES_EDITS, ids=lambda f: f.__name__.strip("_"))
def test_species_edits_on_a_magnetic_host_never_keep_a_replaced_moment(edit):
    parent = _magnetic_alloy()
    before = dict(zip(parent.get_array("atom_id"), parent.get_chemical_symbols(), strict=True))
    reference = parent.copy()
    try:
        out = edit(parent)
    except MagneticMomentsError:
        assert parent.get_chemical_symbols() == reference.get_chemical_symbols()
        assert (_moments(parent) == _moments(reference)).all()
        return
    moments = _moments(out)
    assert moments.shape[0] == len(out) and np.isfinite(moments).all()
    changed = [
        i
        for i, (aid, s) in enumerate(
            zip(out.get_array("atom_id"), out.get_chemical_symbols(), strict=True)
        )
        if before.get(aid) not in (None, s)
    ]
    assert not changed, f"sites {changed} changed species but kept the old moment"


@pytest.mark.parametrize("edit", SPECIES_EDITS, ids=lambda f: f.__name__.strip("_"))
def test_species_edits_without_site_moments_add_none(edit):
    parent = _magnetic_alloy()
    del parent.arrays["initial_magmoms"]
    assert "initial_magmoms" not in edit(parent).arrays
