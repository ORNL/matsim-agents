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

"""MLIP training labels for the campaign material: the six-element alloy, Re/Os transmutation
products and H/He gas, which the pure W/Ta near-equilibrium dataset does not contain.

    alloy_gas_labels.py build --campaign examples/fusion_bcc_1024/campaign.yaml --out DIR
    near_equilibrium_qe.py label --structures DIR/structures.extxyz --qe-config qe.yaml \
        --workdir DIR/runs ...
    near_equilibrium_qe.py collect --structures DIR/structures.extxyz \
        --workdir DIR/runs --out DIR/labelled.extxyz

``build`` writes ``structures.extxyz`` in the format of ``near_equilibrium_qe.py`` (``frame_id``,
``family``, ``kpts``), so the same ``label`` and ``collect`` stages and the same QE protocol apply.
All cells are 3x3x3 conventional bcc (54 sites) on the fixed 3x3x3 k-mesh, except the gas
references. Families:

* ``alloy``         random orderings at the campaign composition (largest remainder on 54 sites)
                    at the Vegard PBE lattice constant: an EOS (linear strain -2%..+2%), the six
                    Voigt strains at +-1% on the first ordering, and Gaussian rattles at three
                    volumes (phonon and QHA force constants of the alloy);
* ``transmutation`` Re and Os substituted on W sites of pure W and of the first alloy ordering,
                    each unrattled and rattled;
* ``gas``           H and He in pure W and in the first alloy ordering: tetrahedral and octahedral
                    interstitials, V1, V1He1, V1He2, V1H1, V1H2, V1He1H1 and a 1NN V2He2, each
                    unrattled and rattled, plus the defect-free host;
* ``gasref``        an H2 molecule at three bond lengths and an isolated He atom in a cubic box
                    (Gamma point), for the gas chemical potentials.

Geometries are unrelaxed single points. Magnetism is not treated: every cell runs spin-unpolarized,
which is an approximation for the Cr-containing alloy cells and for nothing else here.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vs = _load("validation_sets")

SUPERCELL_KPTS = (3, 3, 3)  # fixed campaign k-mesh (docs/hydragnn-stress-and-phonons.md)
EOS_STRAINS = (-0.02, -0.01, 0.0, 0.01, 0.02)
ELASTIC_AMPS = (-0.01, 0.01)
RATTLE_VOLUME_STRAINS = (-0.01, 0.0, 0.01)
RATTLE_SIGMAS = (0.03, 0.08)
DEFECT_RATTLE = 0.03
TRANSMUTATION = {"Re1": {"Re": 1}, "Re3": {"Re": 3}, "Os1": {"Os": 1}, "Os2": {"Os": 2},
                 "Re2Os1": {"Re": 2, "Os": 1}}  # fmt: skip
GAS_BOX_A = 10.0
H2_BONDS = (0.70, 0.75, 0.80)
# k-point references (near_equilibrium_qe.py): the 2-atom cell at the folded 3x3x3 mesh and at the
# mesh of the pure-element labels.
KREF_COARSE, KREF_DENSE = (9, 9, 9), (18, 18, 18)
GAS_SPECIES = ("H", "He")


def _add(frames, atoms, family, fid, kpts=SUPERCELL_KPTS, **info):
    atoms.info.update(
        {"family": family, "frame_id": fid, **{k: v for k, v in info.items() if v is not None}}
    )
    atoms.info["kpts"] = " ".join(map(str, kpts))
    atoms.pbc = True
    frames.append(atoms)


def _rattled(atoms, sigma, rng):
    out = atoms.copy()
    out.positions += rng.normal(scale=sigma, size=out.positions.shape)
    return out


def campaign_composition(path):
    from matsim_agents.core.yamlio import load_yaml_mapping

    composition = load_yaml_mapping(path)["parent_supercell"]["composition"]
    total = sum(composition.values())
    return {k: v / total for k, v in composition.items()}


def alloy_orderings(fractions, a, n, rng):
    cells = []
    for _ in range(n):
        cell = vs._bcc("W", a, rep=3)
        syms = [s for s, k in vs.counts_for(len(cell), fractions).items() for _ in range(k)]
        cell.set_chemical_symbols([syms[j] for j in rng.permutation(len(syms))])
        cells.append(cell)
    return cells


def alloy(frames, orderings, rng):
    nq = vs.nq
    for i, cell in enumerate(orderings):
        for s in EOS_STRAINS:
            _add(frames, nq._strained(cell, s * np.eye(3)), "alloy", f"alloy-{i}-eos-{s:+.3f}",
                 kind="eos", ordering=i, linear_strain=s)  # fmt: skip
        for s in RATTLE_VOLUME_STRAINS:
            for sigma in RATTLE_SIGMAS:
                a = _rattled(nq._strained(cell, s * np.eye(3)), sigma, rng)
                _add(frames, a, "alloy", f"alloy-{i}-rattle-{s:+.3f}-{sigma:.2f}", kind="rattle",
                     ordering=i, linear_strain=s, sigma=sigma)  # fmt: skip
    for k in range(6):
        for amp in ELASTIC_AMPS:
            a = nq._strained(orderings[0], nq._voigt_strain(k, amp))
            _add(frames, a, "alloy", f"alloy-0-elastic-{k}-{amp:+.3f}", kind="elastic",
                 ordering=0, voigt=k, amp=amp)  # fmt: skip


def transmutation(frames, hosts, rng):
    for host_name, host in hosts.items():
        w_sites = [i for i, s in enumerate(host.get_chemical_symbols()) if s == "W"]
        for name, products in TRANSMUTATION.items():
            cell = host.copy()
            picked = rng.choice(w_sites, size=sum(products.values()), replace=False)
            species = [el for el, k in products.items() for _ in range(k)]
            for site, el in zip(picked, species, strict=True):
                cell.symbols[int(site)] = el
            fid = f"tm-{host_name}-{name}"
            _add(frames, cell, "transmutation", fid, kind=name, host=host_name)
            _add(frames, _rattled(cell, DEFECT_RATTLE, rng), "transmutation", f"{fid}-rattle",
                 kind=name, host=host_name, sigma=DEFECT_RATTLE)  # fmt: skip


def gas_specs(a, nn):
    """``name -> GasComplexSpec`` around site 0 of a 3x3x3 bcc host; ``nn`` is a 1NN of site 0."""
    from matsim_agents.science.defects.gas import GasComplexSpec, GasPlacement

    def p(species, placement, anchor=0):
        anchor = None if placement == "cluster_centroid" else anchor
        return GasPlacement(species=species, placement=placement, anchor_site=anchor)

    def spec(vac=(), *gas):
        return GasComplexSpec(vacancy_sites=tuple(vac), gas=gas, lattice_parameter=a)

    return {
        "He-tet": spec((), p("He", "tetrahedral")),
        "He-oct": spec((), p("He", "octahedral")),
        "H-tet": spec((), p("H", "tetrahedral")),
        "H-oct": spec((), p("H", "octahedral")),
        "V1": spec((0,)),
        "V1He1": spec((0,), p("He", "vacancy")),
        "V1He2": spec((0,), p("He", "vacancy"), p("He", "vacancy")),
        "V1H1": spec((0,), p("H", "vacancy")),
        "V1H2": spec((0,), p("H", "vacancy"), p("H", "vacancy")),
        "V1He1H1": spec((0,), p("He", "vacancy"), p("H", "vacancy")),
        "V2He2": spec((0, nn), p("He", "cluster_centroid"), p("He", "cluster_centroid")),
    }


def gas(frames, hosts, a_of, rng):
    from matsim_agents.science.defects.gas import generate_gas_complex

    for host_name, host in hosts.items():
        _add(frames, host.copy(), "gas", f"gas-{host_name}-bulk", kind="bulk", host=host_name)
        for name, spec in gas_specs(a_of[host_name], int(vs._nn(host, 0)[0])).items():
            atoms, config = generate_gas_complex(host, f"{host_name}-3x3x3", spec)
            del atoms.arrays["atom_id"]
            fid = f"gas-{host_name}-{name}"
            _add(frames, atoms, "gas", fid, kind=name, host=host_name, notation=config.notation)
            _add(frames, _rattled(atoms, DEFECT_RATTLE, rng), "gas", f"{fid}-rattle", kind=name,
                 host=host_name, notation=config.notation, sigma=DEFECT_RATTLE)  # fmt: skip


def gas_references(frames):
    from ase import Atoms

    box = np.eye(3) * GAS_BOX_A
    centre = np.full(3, GAS_BOX_A / 2)
    for d in H2_BONDS:
        h2 = Atoms("H2", positions=[centre - [d / 2, 0, 0], centre + [d / 2, 0, 0]], cell=box)
        _add(frames, h2, "gasref", f"gasref-H2-{d:.2f}", kpts=(1, 1, 1), kind="H2", bond=d)
    _add(frames, Atoms("He", positions=[centre], cell=box), "gasref", "gasref-He", kpts=(1, 1, 1),
         kind="He")  # fmt: skip


def kpoint_references(frames, start):
    """Per-element reference pairs that carry each 54-site frame from 3x3x3 to the dense mesh.

    A frame of lattice constant ``a`` and cell ``3a (I + eps)`` gets, for every metal element ``X``
    in it, the 2-atom bcc ``X`` cell at ``a (I + eps)`` on the folded coarse mesh and on the dense
    mesh. ``kref_terms`` weights each pair by the fraction of ``X`` among the metal atoms; collect
    adds ``N * sum_X w_X (e_dense - e_coarse)_X`` and the matching stress. For an alloy this is an
    approximation (the k-point error of the mixture taken as the composition-weighted error of the
    pure elements in the same cell); H/He atoms take the host's correction.
    """
    from collections import Counter

    refs, by_key = [], {}
    for f in frames:
        if tuple(vs.nq._frame_kpts(f)) != SUPERCELL_KPTS:
            continue
        a = float(f.info["lattice_parameter"])
        deformation = f.cell.array / (3 * a)
        metals = Counter(s for s in f.get_chemical_symbols() if s not in GAS_SPECIES)
        n_metal = sum(metals.values())
        terms = []
        for el, count in sorted(metals.items()):
            key = (el, round(a, 6), tuple(np.round(deformation, 9).ravel()))
            if key not in by_key:
                pair = []
                for role, mesh in (("coarse", KREF_COARSE), ("dense", KREF_DENSE)):
                    ref = vs._bcc(el, a)
                    ref.set_cell(ref.cell.array @ deformation, scale_atoms=True)
                    fid = f"kref-{start + len(refs):04d}-{el}-{role}"
                    _add(refs, ref, vs.nq.KREF_FAMILY, fid, kpts=mesh, kref_role=role, element=el)
                    pair.append(fid)
                by_key[key] = pair
            coarse, dense = by_key[key]
            terms.append(f"{coarse}:{dense}:{count / n_metal:.10g}")
        f.info["kref_terms"] = " ".join(terms)
    return refs


def build(args) -> int:
    from collections import Counter

    from ase.io import write

    rng = np.random.default_rng(args.seed)
    fractions = campaign_composition(args.campaign)
    a_alloy = args.a or sum(f * vs.A_PBE[el] for el, f in fractions.items())
    orderings = alloy_orderings(fractions, a_alloy, args.orderings, rng)
    hosts = {"W": vs._bcc("W", vs.A_PBE["W"], rep=3), "alloy": orderings[0]}
    a_of = {"W": vs.A_PBE["W"], "alloy": a_alloy}
    frames: list = []
    if "alloy" in args.families:
        alloy(frames, orderings, rng)
    if "transmutation" in args.families:
        transmutation(frames, hosts, rng)
    if "gas" in args.families:
        gas(frames, hosts, a_of, rng)
        gas_references(frames)
    for f in frames:
        f.info["lattice_parameter"] = a_of["W"] if f.info.get("host") == "W" else a_alloy
    if not args.no_kref:
        frames += kpoint_references(frames, start=len(frames))
    ids = [f.info["frame_id"] for f in frames]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate frame ids")
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "structures.extxyz", frames, format="extxyz")
    summary = {
        "frames": len(frames),
        "a_alloy_A": round(a_alloy, 4),
        "by_family": dict(Counter(f.info["family"] for f in frames)),
        "elements": sorted({s for f in frames for s in f.get_chemical_symbols()}),
    }
    print(json.dumps(summary))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--campaign", required=True, type=Path, help="campaign.yaml (composition)")
    b.add_argument("--a", type=float, default=None, help="alloy lattice constant (default: Vegard)")
    b.add_argument("--orderings", type=int, default=4)
    b.add_argument("--families", nargs="+", default=["alloy", "transmutation", "gas"],
                   choices=["alloy", "transmutation", "gas"])  # fmt: skip
    b.add_argument("--no-kref", action="store_true", help="omit the k-point references")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
