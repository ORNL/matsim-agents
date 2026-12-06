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
"""Build the generic DEMO-class sector CAD and export a DAGMC .h5m (run in the cad-dagmc env).

    .hpc-build/lux/cad-dagmc/bin/python -I scripts/neutronics/build_demo_sector.py --out runs/demo-sector

Writes dagmc.h5m and geometry.json (parameters, layer order, CAD volumes in cm^3 per tag).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cad_to_dagmc
import cadquery as cq
import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_sector_geometry as g  # noqa: E402

MARGIN_DEG = 1.0


def _wire(points, offset_m):
    """Closed polygonal poloidal face (straight segments sweep to cones/planes: robust to mesh, unlike splines)."""
    face = cq.Face.makeFromWires(
        cq.Wire.makePolygon([cq.Vector(r, 0, z) for r, z in points], close=True)
    )
    if offset_m:
        face = cq.Face.makeFromWires(face.outerWire().offset2D(offset_m, "intersection")[0])
    return face


def _revolve(face):
    """Sweep the poloidal face through the sector plus MARGIN_DEG on each side.

    The reflective planes of the OpenMC model cut through the interior of the DAGMC volumes. If the CAD
    side faces coincided with them, rays travelling in the plane found no intersection and were lost.
    """
    solid = cq.Solid.revolve(
        face, g.SECTOR_DEG + 2 * MARGIN_DEG, cq.Vector(0, 0, 0), cq.Vector(0, 0, 1)
    )
    return solid.rotate(cq.Vector(0, 0, 0), cq.Vector(0, 0, 1), -MARGIN_DEG)


def _moment(face):
    """(area, area * centroid R) of a poloidal face, for Pappus."""
    return face.Area(), face.Area() * face.Center().x


def _pappus_cm3(area_moment: float) -> float:
    """Sector volume from the first moment of a poloidal face. The mass-property volume of swept spline
    surfaces is only good to ~0.5 %, more than the whole 2 mm tungsten layer."""
    return 2 * math.pi * area_moment * (g.SECTOR_DEG / 360.0) * 1e6


def layer_solids():
    """[(tag, shell solid, volume_cm3)] from the plasma outward; shell = outer sector solid - inner sector solid."""
    pts = g.plasma_boundary()
    radii = [0.0]
    for _, t in g.LAYERS:
        radii.append(radii[-1] + t)
    inner_face = _wire(pts, 0.0)
    inner = _revolve(inner_face)
    out = [("plasma", inner, _pappus_cm3(_moment(inner_face)[1]))]
    for (tag, _), r_out in zip(g.LAYERS, radii[1:], strict=True):
        outer_face = _wire(pts, r_out)
        outer = _revolve(outer_face)
        shell = outer.cut(inner)
        if not shell.isValid() or not shell.Solids():
            raise RuntimeError(f"layer {tag} produced an invalid solid")
        out.append((tag, shell, _pappus_cm3(_moment(outer_face)[1] - _moment(inner_face)[1])))
        inner, inner_face = outer, outer_face
    return out


def fix_faceting_tolerance(h5m: str, tol_cm: float = 1e-3) -> None:
    """Make the DAGMC 3.2.4 in the OpenMC env read a valid faceting tolerance.

    cad_to_dagmc 0.16 stores it as tag FACETING_TOLERANCE with datasets; DAGMC 3.2.4 looks for the tag
    FACETING_TOL as HDF5 attributes and otherwise reads uninitialised memory ("Using faceting tolerance:
    3e-317"), which loses particles. 1e-3 cm is DAGMC's own default.
    """
    with h5py.File(h5m, "r+") as f:
        tags = f["tstt/tags"]
        if "FACETING_TOL" in tags:
            del tags["FACETING_TOL"]
        f.copy("tstt/tags/FACETING_TOLERANCE", "tstt/tags/FACETING_TOL")
        grp = tags["FACETING_TOL"]
        for key in ("global", "default"):
            del grp[key]
            grp.attrs.create(key, np.array([tol_cm]), dtype=np.float64)
        grp["values"][...] = tol_cm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-mesh-cm", type=float, default=15.0, help="maximum surface facet size")
    ap.add_argument("--min-mesh-cm", type=float, default=0.2, help="minimum surface facet size")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = cad_to_dagmc.CadToDagmc()
    volumes = {}
    for tag, solid, volume_cm3 in layer_solids():
        # CAD units are metres; DAGMC/OpenMC use cm (scale_factor on export).
        model.add_cadquery_object(
            cq.Workplane("XY").add(solid), material_tags=["vacuum" if tag == "plasma" else tag]
        )
        volumes[tag] = volume_cm3
    h5m = model.export_dagmc_h5m_file(
        filename=str(args.out / "dagmc.h5m"),
        implicit_complement_material_tag="vacuum",
        scale_factor=100.0,
        meshing_backend="gmsh",
        min_mesh_size=args.min_mesh_cm,
        max_mesh_size=args.max_mesh_cm,
    )
    fix_faceting_tolerance(str(h5m))
    meta = {
        "R0_m": g.R0_M,
        "a_m": g.A_M,
        "kappa": g.KAPPA,
        "delta": g.DELTA,
        "sector_deg": g.SECTOR_DEG,
        "cad_margin_deg_each_side": MARGIN_DEG,
        "layers_m": g.LAYERS,
        "volumes_cm3": volumes,
        "source_rate_sector_per_s": g.SOURCE_RATE_SECTOR_PER_S,
        "cad_to_dagmc": cad_to_dagmc.__version__,
        "mesh_cm": {"min": args.min_mesh_cm, "max": args.max_mesh_cm, "backend": "gmsh"},
        "faceting_tol_cm": 1e-3,
    }
    (args.out / "geometry.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", h5m)


if __name__ == "__main__":
    main()
