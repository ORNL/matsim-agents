#!/usr/bin/env python3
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

"""Build the exact self-contained Codabench upload archive."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

from validate_bundle import validate_bundle

HERE = Path(__file__).resolve().parent
STATIC_ENTRIES = (
    "competition.yaml",
    "logo.png",
    "pages",
    "scoring_program",
    "starting_kit",
)


def _copy(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def build_bundle(output: Path, public_data: Path, reference_data: Path) -> Path:
    """Assemble and validate an upload without modifying the source tree."""
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="matsim-codabench-") as temp:
        stage = Path(temp) / "competition"
        stage.mkdir()
        for rel in STATIC_ENTRIES:
            _copy(HERE / rel, stage / rel)
        _copy(public_data.resolve(), stage / "public_data")
        _copy(reference_data.resolve(), stage / "reference_data")

        # Participant-facing utilities are deliberately copied into the
        # starting kit because Codabench does not include sibling directories.
        for rel in (
            "baselines",
            "mlip",
            "run_baselines.py",
            "evaluate.py",
            "package_submission.py",
            "requirements.txt",
            "requirements-mace.txt",
            "requirements-fairchem.txt",
        ):
            _copy(HERE / rel, stage / "starting_kit" / rel)
        _copy(
            HERE.parents[1] / "src/matsim_agents/core/energy_references.py",
            stage / "starting_kit/energy_references.py",
        )
        # The participant kit imports the small magnetic-label probe from energy_references.
        # Keep that dependency inside the archive instead of requiring an installed package.
        _copy(
            HERE.parents[1] / "src/matsim_agents/__init__.py",
            stage / "starting_kit/matsim_agents/__init__.py",
        )
        _copy(
            HERE.parents[1] / "src/matsim_agents/core/__init__.py",
            stage / "starting_kit/matsim_agents/core/__init__.py",
        )
        _copy(
            HERE.parents[1] / "src/matsim_agents/core/magnetic_labels.py",
            stage / "starting_kit/matsim_agents/core/magnetic_labels.py",
        )

        errors = validate_bundle(stage, release=True)
        if errors:
            raise ValueError("Invalid Codabench release bundle:\n  - " + "\n  - ".join(errors))

        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(stage.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(stage).as_posix())
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--public-data", required=True, type=Path)
    parser.add_argument("--reference-data", required=True, type=Path)
    args = parser.parse_args()
    print(build_bundle(args.output, args.public_data, args.reference_data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
