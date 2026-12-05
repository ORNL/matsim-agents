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

"""Run one MLIP relaxation pass over a checked-in paper-case seed set.

Select the model with ``--mlip-config FILE`` (a YAML with an ``mlip:`` block, e.g.
``examples/mlip/uma-s-1p1-omat.yaml``); without it the executor reads the file
named by ``MATSIM_MLIP_CONFIG``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import uuid
from datetime import datetime
from pathlib import Path

from ase.io import read

from matsim_agents.backends.mlip.arguments import add_mlip_arguments, mlip_config_from_args
from matsim_agents.backends.mlip.config import MLIPConfig
from matsim_agents.agents.objective_graph import build_graph
from matsim_agents.agents.state import MatSimState

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEED_ROOT = Path(__file__).resolve().parent / "seeds"
OUT_ROOT = Path(os.environ.get("OUT_DIR", PROJECT_ROOT / "out_singlepass"))
CASES = ("cu_bht", "hea_bcc", "hea_fcc", "lifepo4", "phosphorene", "zn_formate")


def stage_seeds(case: str, destination: Path) -> list[Path]:
    """Copy the checked-in seeds for one case into its run directory."""
    sources = sorted(SEED_ROOT.glob(f"{case}_*"))
    if not sources:
        raise FileNotFoundError(
            f"No seed structures found for {case} in {SEED_ROOT}. "
            "Cu-BHT requires a supplied cu_bht_monolayer.cif."
        )
    destination.mkdir(parents=True, exist_ok=True)
    staged = []
    for source in sources:
        target = destination / source.name
        shutil.copy2(source, target)
        staged.append(target.resolve())
    return staged


def make_objective(case: str, seed_paths: list[Path]) -> str:
    structures = "\n".join(f"- {path}" for path in seed_paths)
    return (
        f"Relax each supplied seed structure for the {case} paper case using the configured "
        "MLIP. Compare relaxed energies per atom, rank the structures, and report their "
        f"initial and optimized structure paths.\n{structures}"
    )


def _energy_per_atom_ranking(results: list[object]) -> list[dict[str, object]]:
    ranking = []
    for result in results:
        if not result.converged:
            continue
        optimized_path = Path(result.optimized_structure_path)
        atom_count = len(read(optimized_path))
        if atom_count == 0:
            raise ValueError(f"optimized structure has no atoms: {optimized_path}")
        total_energy = float(result.final_energy_eV)
        ranking.append(
            {
                "optimized_structure_path": str(optimized_path),
                "atom_count": atom_count,
                "total_energy_eV": total_energy,
                "energy_per_atom_eV": total_energy / atom_count,
            }
        )
    ranking.sort(key=lambda row: row["energy_per_atom_eV"])
    for rank, row in enumerate(ranking, start=1):
        row["rank"] = rank
    return ranking


def run_case(case: str, run_dir: Path, mlip: MLIPConfig | None) -> None:
    case_dir = run_dir / case
    seed_paths = stage_seeds(case, case_dir / "seeds")
    objective = make_objective(case, seed_paths)
    config = {
        "configurable": {
            "thread_id": str(uuid.uuid4()),
            "mlip": mlip.model_dump(mode="json") if mlip is not None else None,
            "output_dir": str(case_dir / "relaxations"),
        }
    }
    final = build_graph().invoke(MatSimState(objective=objective), config=config)
    analysis = str(final.get("analysis") or "")
    ranking = _energy_per_atom_ranking(final.get("results") or [])
    (case_dir / "energy_ranking.json").write_text(
        json.dumps(ranking, indent=2) + "\n", encoding="utf-8"
    )
    if ranking:
        ranking_text = "\n".join(
            f"{item['rank']}. {Path(item['optimized_structure_path']).name}: "
            f"{item['energy_per_atom_eV']:.6f} eV/atom "
            f"({item['total_energy_eV']:.6f} eV; {item['atom_count']} atoms)"
            for item in ranking
        )
        analysis = (
            f"{analysis}\n\nEnergy-per-atom ranking (normalized by atom count):\n{ranking_text}"
        )
    (case_dir / "objective.txt").write_text(objective + "\n", encoding="utf-8")
    (case_dir / "analysis.txt").write_text(analysis + "\n", encoding="utf-8")
    print(f"\n=== {case}: {len(final.get('results', []))} relaxation(s) ===")
    print(analysis)


def _run_directory() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    run_id = os.environ.get("RUN_ID", f"run-{timestamp}-{job_id}-{uuid.uuid4().hex[:8]}")
    path = OUT_ROOT / run_id
    path.mkdir(parents=True, exist_ok=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case", choices=CASES)
    selection.add_argument("--all", action="store_true")
    parser.add_argument(
        "--seeds-only", action="store_true", help="Stage seed files without running the graph."
    )
    add_mlip_arguments(parser)
    args = parser.parse_args()
    mlip = mlip_config_from_args(parser, args)

    cases = CASES if args.all else (args.case,)
    run_dir = _run_directory()
    print(f"Run directory: {run_dir}")
    for case in cases:
        try:
            if args.seeds_only:
                paths = stage_seeds(case, run_dir / case / "seeds")
                print(f"[{case}] staged {len(paths)} seed structure(s)")
            else:
                run_case(case, run_dir, mlip)
        except FileNotFoundError as exc:
            print(f"[{case}] skipped: {exc}")


if __name__ == "__main__":
    main()
