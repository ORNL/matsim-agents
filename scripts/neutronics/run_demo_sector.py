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

# ruff: noqa: E501
"""Fixed-source OpenMC transport in the generic DEMO-class sector (run in the openmc-dagmc env).

    source <repo>/.hpc-build/lux/openmc-dagmc/activate.sh
    python -I scripts/neutronics/run_demo_sector.py --geometry runs/demo-sector --out runs/demo-sector/transport \
        --particles 20000 --batches 20 --seed 1

Needs dagmc.h5m + geometry.json from build_demo_sector.py. Writes neutron-spectrum.json (same schema as
`matsim-agents external openmc spectrum`: integrated n/cm2/s per group in the armour, with per-group
standard deviations) plus transport-summary.json (TBR, per-layer flux totals, armour damage energy and NRT
dpa rate, provenance). --armour-composition replaces the pure-W armour with an alloy (atom fractions).
The result is unvalidated: see docs/external/fusion-neutronics-model.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import openmc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_sector_geometry as g  # noqa: E402

# Assumed constituent volume fractions of the homogenised layers (see the document, section 4).
HCPB_FRACTIONS = {"beryllium": 0.38, "li4sio4": 0.12, "eurofer": 0.15, "helium": 0.35}
FIRST_WALL_FRACTIONS = {"eurofer": 0.80, "helium": 0.20}
BACK_PLATE_FRACTIONS = {"eurofer": 0.60, "helium": 0.40}
STEEL_WATER_FRACTIONS = {"steel316": 0.60, "water": 0.40}
LI6_ENRICHMENT_PERCENT = 60.0
SOURCE_KT_EV = 15.0e3
SOURCE_PROFILE_EXPONENT = 2.0  # n_fus ~ (1 - s^2)^2 over the normalised minor radius s
N_SOURCE_POINTS = 20000
# Displacement threshold energies Ed (eV), ASTM E521 / Konobeyev et al. 2017 where tabulated.
ED_EV = {
    "W": 90.0,
    "Ta": 90.0,
    "Mo": 60.0,
    "Cr": 40.0,
    "V": 40.0,
    "Ti": 30.0,
    "Hf": 61.0,
    "Re": 90.0,
    "Os": 90.0,
}


def armour_composition(text: str | None) -> dict[str, float]:
    """Atom fractions of the armour: pure W by default, else a JSON object of positive fractions summing to 1."""
    if not text:
        return {"W": 1.0}
    comp = {str(k): float(v) for k, v in json.loads(text).items()}
    if not comp or any(not math.isfinite(v) or v <= 0 for v in comp.values()):
        raise ValueError("armour composition needs positive finite atom fractions")
    if not math.isclose(sum(comp.values()), 1.0, abs_tol=1e-6):
        raise ValueError("armour composition atom fractions must sum to 1")
    return comp


def nrt_dpa_rate(
    damage_energy_ev_per_s: float, atoms: float, composition: dict[str, float]
) -> float:
    """NRT dpa per second: 0.8 x damage energy / (2 Ed), Ed the composition-weighted threshold."""
    missing = sorted(set(composition) - set(ED_EV))
    if missing:
        raise ValueError(f"no displacement threshold for {missing}")
    ed = sum(frac * ED_EV[e] for e, frac in composition.items())
    return 0.8 * damage_energy_ev_per_s / (2.0 * ed) / atoms


def build_materials(
    armour: dict[str, float] | None = None, armour_density: float = 19.3
) -> dict[str, openmc.Material]:
    eurofer = openmc.Material(name="eurofer")
    for nuc, wo in {
        "Fe": 89.06,
        "Cr": 9.0,
        "W": 1.1,
        "Mn": 0.4,
        "V": 0.2,
        "Ta": 0.12,
        "C": 0.11,
    }.items():
        eurofer.add_element(nuc, wo, "wo")
    eurofer.set_density("g/cm3", 7.8)
    steel = openmc.Material(name="steel316")
    for nuc, wo in {"Fe": 65.5, "Cr": 17.5, "Ni": 12.0, "Mo": 2.5, "Mn": 2.0, "Si": 0.5}.items():
        steel.add_element(nuc, wo, "wo")
    steel.set_density("g/cm3", 7.93)
    be = openmc.Material(name="beryllium")
    be.add_element("Be", 1.0)
    be.set_density("g/cm3", 1.85)
    li = openmc.Material(name="li4sio4")
    li.add_elements_from_formula(
        "Li4SiO4", enrichment=LI6_ENRICHMENT_PERCENT, enrichment_target="Li6", enrichment_type="ao"
    )
    li.set_density("g/cm3", 2.4)
    he = openmc.Material(name="helium")
    he.add_element("He", 1.0)
    he.set_density("g/cm3", 0.004)
    water = openmc.Material(name="water")
    water.add_elements_from_formula("H2O")
    water.set_density("g/cm3", 0.75)
    w = openmc.Material(name="tungsten")
    for element, frac in (armour or {"W": 1.0}).items():
        w.add_element(element, frac, "ao")
    w.set_density("g/cm3", armour_density)
    parts = {m.name: m for m in (eurofer, steel, be, li, he, water)}

    def mix(name, fractions):
        m = openmc.Material.mix_materials(
            [parts[k] for k in fractions], list(fractions.values()), "vo", name=name
        )
        return m

    return {
        "tungsten": w,
        "eurofer_first_wall": mix("eurofer_first_wall", FIRST_WALL_FRACTIONS),
        "hcpb_breeder_zone": mix("hcpb_breeder_zone", HCPB_FRACTIONS),
        "eurofer_back_plate": mix("eurofer_back_plate", BACK_PLATE_FRACTIONS),
        "shield": mix("shield", STEEL_WATER_FRACTIONS),
        "vacuum_vessel": mix("vacuum_vessel", STEEL_WATER_FRACTIONS),
    }


def plasma_source(seed: int) -> openmc.IndependentSource:
    """Plasma-volume D-T source: Miller-shaped D-section, parabolic-squared profile, uniform in the sector angle."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0, 1, N_SOURCE_POINTS)
    th = rng.uniform(0, 2 * np.pi, N_SOURCE_POINTS)
    phi = rng.uniform(0, math.radians(g.SECTOR_DEG), N_SOURCE_POINTS)
    d = math.asin(g.DELTA)
    u = th + d * np.sin(th)
    r = g.R0_M + s * g.A_M * np.cos(u)
    z = s * g.KAPPA * g.A_M * np.sin(th)
    jac = (
        s
        * g.KAPPA
        * g.A_M**2
        * (np.cos(u) * np.cos(th) + np.sin(u) * (1 + d * np.cos(th)) * np.sin(th))
    )
    strength = np.abs(jac) * r * (1 - s**2) ** SOURCE_PROFILE_EXPONENT
    xyz = np.stack([r * np.cos(phi), r * np.sin(phi), z]) * 100.0  # m -> cm
    src = openmc.IndependentSource()
    src.space = openmc.stats.PointCloud(xyz.T, strength)
    src.angle = openmc.stats.Isotropic()
    src.energy = openmc.stats.muir(14.08e6, 5, SOURCE_KT_EV)
    src.particle = "neutron"
    return src


def build_model(
    geometry_dir: Path,
    particles: int,
    batches: int,
    seed: int,
    armour: dict[str, float] | None = None,
    armour_density: float = 19.3,
):
    mats = build_materials(armour, armour_density)
    dag = openmc.DAGMCUniverse(str(geometry_dir / "dagmc.h5m"), auto_geom_ids=True)
    phi = math.radians(g.SECTOR_DEG)
    p0 = openmc.Plane(a=0.0, b=1.0, c=0.0, d=0.0, boundary_type="reflective")
    p1 = openmc.Plane(a=math.sin(phi), b=-math.cos(phi), c=0.0, d=0.0, boundary_type="reflective")
    cyl = openmc.ZCylinder(r=1500.0, boundary_type="vacuum")
    zlo, zhi = (
        openmc.ZPlane(z0=-800.0, boundary_type="vacuum"),
        openmc.ZPlane(z0=800.0, boundary_type="vacuum"),
    )
    cell = openmc.Cell(fill=dag, region=+p0 & +p1 & -cyl & +zlo & -zhi)
    model = openmc.Model(openmc.Geometry([cell]), openmc.Materials(list(mats.values())))
    model.settings = openmc.Settings(
        run_mode="fixed source", particles=particles, batches=batches, seed=seed
    )
    model.settings.source = plasma_source(seed)
    model.settings.output = {"tallies": False}
    model.settings.max_lost_particles = int(os.environ.get("DEMO_MAX_LOST", "10"))
    model.settings.rel_max_lost_particles = float(os.environ.get("DEMO_REL_MAX_LOST", "1e-6"))
    edges = np.array(openmc.mgxs.GROUP_STRUCTURES["VITAMIN-J-175"])
    efilter = openmc.EnergyFilter(edges)
    tallies = []
    for tag, mat in mats.items():
        t = openmc.Tally(name=f"flux:{tag}")
        t.filters = [openmc.MaterialFilter([mat]), efilter]
        t.scores = ["flux"]
        tallies.append(t)
    tbr = openmc.Tally(name="tritium_production")
    tbr.filters = [openmc.MaterialFilter([mats["hcpb_breeder_zone"]])]
    tbr.scores = ["(n,Xt)"]
    tallies.append(tbr)
    damage = openmc.Tally(name="damage_energy:tungsten")
    damage.filters = [openmc.MaterialFilter([mats["tungsten"]])]
    damage.scores = ["damage-energy"]
    tallies.append(damage)
    model.tallies = openmc.Tallies(tallies)
    return model, mats, edges


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--geometry", type=Path, required=True, help="directory with dagmc.h5m and geometry.json"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--particles", type=int, default=20000)
    ap.add_argument("--batches", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--identity", default="demo-hcpb-sector-generic")
    ap.add_argument(
        "--armour-composition",
        help='armour atom fractions as JSON, e.g. \'{"W": 0.625, "Ta": 0.375}\'',
    )
    ap.add_argument("--armour-density", type=float, default=19.3, help="armour density, g/cm3")
    args = ap.parse_args()
    composition = armour_composition(args.armour_composition)
    meta = json.loads((args.geometry / "geometry.json").read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    model, mats, edges = build_model(
        args.geometry, args.particles, args.batches, args.seed, composition, args.armour_density
    )
    sp_path = Path(model.run(cwd=str(args.out)))
    rate = float(meta["source_rate_sector_per_s"])
    vol = meta["volumes_cm3"]
    with openmc.StatePoint(sp_path) as sp:

        def group_flux(tag):
            t = sp.get_tally(name=f"flux:{tag}")
            mean = t.mean.ravel() * rate / vol[tag]
            std = t.std_dev.ravel() * rate / vol[tag]
            return mean, std

        mean, std = group_flux("tungsten")
        trit = sp.get_tally(name="tritium_production")
        tbr, tbr_err = float(trit.mean.ravel()[0]), float(trit.std_dev.ravel()[0])
        totals = {tag: float(group_flux(tag)[0].sum()) for tag in mats}
        dmg = sp.get_tally(name="damage_energy:tungsten")
        # damage-energy is eV per source particle; x source rate gives eV/s in the armour.
        damage_ev_s = float(dmg.mean.ravel()[0]) * rate
        damage_ev_s_err = float(dmg.std_dev.ravel()[0]) * rate
    atoms = mats["tungsten"].get_nuclide_atom_densities()
    atoms_in_armour = sum(atoms.values()) * 1e24 * vol["tungsten"]
    dpa_s = nrt_dpa_rate(damage_ev_s, atoms_in_armour, composition)
    doc = {
        "identity": args.identity,
        "energy_boundaries": [float(e) for e in edges],
        "energy_units": "eV",
        "flux": [float(x) for x in mean],
        "flux_units": "n/cm2/s",
        "value_kind": "integrated",
        "normalization": "absolute",
        "provenance": {
            "source": "matsim-demo-sector-transport",
            "openmc_version": openmc.__version__,
            "model_doc": "docs/external/fusion-neutronics-model.md",
            "dagmc_sha256": sha256(args.geometry / "dagmc.h5m"),
            "geometry_json_sha256": sha256(args.geometry / "geometry.json"),
            "statepoint_sha256": sha256(sp_path),
            "cross_sections": os.environ.get("OPENMC_CROSS_SECTIONS", ""),
            "source_rate_per_s": rate,
            "fusion_power_W": g.FUSION_POWER_W,
            "tally_volume_cm3": vol["tungsten"],
            "flux_standard_deviation": [float(x) for x in std],
            "tally_composition": composition,
            "particles": args.particles,
            "batches": args.batches,
            "seed": args.seed,
            "qualification": "unvalidated",
        },
    }
    (args.out / "neutron-spectrum.json").write_text(
        json.dumps(doc, indent=2, sort_keys=True) + "\n"
    )
    summary = {
        "tbr_sector_full_coverage": tbr,
        "tbr_std_dev": tbr_err,
        "total_flux_n_cm2_s_by_layer": totals,
        "armour_composition": composition,
        "armour_damage_energy_eV_per_s": damage_ev_s,
        "armour_damage_energy_std_dev_eV_per_s": damage_ev_s_err,
        "armour_nrt_dpa_per_s": dpa_s,
        "armour_nrt_dpa_per_fpy": dpa_s * 3.15576e7,
        "dpa_note": "NRT estimate from the OpenMC damage-energy tally and composition-weighted Ed; arc-dpa "
        "and cascade survival are applied later by the cascade stages.",
        "note": "TBR counts tritium from (n,Xt) in the breeder zone per source neutron for a 100 % blanket "
        "coverage slice; ports, divertor, gaps and the real coverage lower it.",
    }
    (args.out / "transport-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
