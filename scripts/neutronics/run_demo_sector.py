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
`matsim-agents external openmc spectrum`: integrated n/cm2/s per group in the tungsten armour, with per-group
standard deviations) plus transport-summary.json (TBR, per-layer flux/heating-free totals, provenance).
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


def build_materials() -> dict[str, openmc.Material]:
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
    w.add_element("W", 1.0)
    w.set_density("g/cm3", 19.3)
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


def build_model(geometry_dir: Path, particles: int, batches: int, seed: int):
    mats = build_materials()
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
    args = ap.parse_args()
    meta = json.loads((args.geometry / "geometry.json").read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    model, mats, edges = build_model(args.geometry, args.particles, args.batches, args.seed)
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
    composition = {"W": 1.0}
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
        "note": "TBR counts tritium from (n,Xt) in the breeder zone per source neutron for a 100 % blanket "
        "coverage slice; ports, divertor, gaps and the real coverage lower it.",
    }
    (args.out / "transport-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
