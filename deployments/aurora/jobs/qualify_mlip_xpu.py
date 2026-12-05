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

"""Qualify checkpoint-backed MLIP energy/forces without allowing CPU fallback.

The model is the ``mlip:`` block of ``--mlip-config FILE``; it must select
``device: xpu``.
"""

from __future__ import annotations

import argparse
import faulthandler
import importlib
import json
import math
import platform
import signal
import time
import traceback
from pathlib import Path

from matsim_agents.backends.mlip.arguments import add_mlip_arguments, mlip_config_from_args
from matsim_agents.backends.mlip.config import MLIPBackendConfig


def validate_predictions(energy: float, forces: list[list[float]], atom_count: int) -> None:
    if not math.isfinite(energy):
        raise ValueError("Nonfinite model energy")
    if len(forces) != atom_count or any(len(row) != 3 for row in forces):
        raise ValueError("Unexpected model force shape")
    if any(not math.isfinite(value) for row in forces for value in row):
        raise ValueError("Nonfinite model forces")


def verify_model_residency(calculator, backend: str) -> list[str]:
    from matsim_agents.backends.mlip.calculator import _find_torch_module

    if backend == "hydragnn":
        roots = [getattr(calculator, "model", None)]
        if _find_torch_module(roots[0]) is None:
            raise RuntimeError("HydraGNN qualification requires the branch-7 (OMat24) GNN model")
    else:
        roots = [calculator, getattr(calculator, "predictor", None)]
        roots.extend(getattr(calculator, "models", []) or [])
    modules = {}
    for root in roots:
        model = _find_torch_module(root)
        if model is not None:
            modules[id(model)] = model
    devices = set()
    for model in modules.values():
        model_devices = {str(parameter.device) for parameter in model.parameters()}
        if not model_devices or any(not device.startswith("xpu:") for device in model_devices):
            raise RuntimeError(f"Model is not exclusively resident on XPU: {sorted(model_devices)}")
        devices.update(model_devices)
    if not devices:
        raise RuntimeError("No model parameters available for XPU residency verification")
    return sorted(devices)


class Progress:
    def __init__(self, output: Path, backend: str):
        self.path = output.with_suffix(".progress.json")
        self.backend = backend
        self.started = time.monotonic()
        self.last_stage = "starting"

    def stage(self, name: str) -> None:
        self.last_stage = name
        record = {
            "backend": self.backend,
            "stage": name,
            "elapsed_seconds": round(time.monotonic() - self.started, 3),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(self.path)
        print(json.dumps(record), flush=True)


def qualify(cfg: MLIPBackendConfig, progress: Progress) -> dict:
    progress.stage("import_torch")
    import torch

    progress.stage("import_ase")
    from ase.build import bulk

    progress.stage("import_matsim_calculators")
    importlib.import_module("matsim_agents.backends.mlip.calculator")

    progress.stage("xpu_availability")
    if not torch.xpu.is_available():
        raise RuntimeError("No XPU visible; qualification must run under mpiexec on a compute node")
    progress.stage("xpu_set_device")
    torch.xpu.set_device(0)
    progress.stage("xpu_allocate_probe")
    probe = torch.tensor([2.0, 3.0], device="xpu")
    progress.stage("xpu_arithmetic_probe")
    if float((probe * probe).sum().cpu()) != 13.0:
        raise RuntimeError("XPU arithmetic probe failed")
    progress.stage("load_checkpoint_and_build_calculator")
    calculator = cfg.build_calculator()
    progress.stage("construct_silicon_input")
    atoms = bulk("Si", "diamond", a=5.43)
    atoms.positions[1, 0] += 0.02
    atoms.calc = calculator
    progress.stage("predict_energy")
    energy = float(atoms.get_potential_energy())
    progress.stage("predict_forces")
    forces = atoms.get_forces().tolist()
    progress.stage("synchronize_xpu")
    torch.xpu.synchronize()
    progress.stage("verify_model_residency")
    devices = verify_model_residency(calculator, cfg.backend)
    progress.stage("validate_predictions")
    validate_predictions(energy, forces, len(atoms))
    return {
        "status": "PASSED",
        "backend": cfg.backend,
        "model": cfg.model_identifier(),
        "host": platform.node(),
        "torch": torch.__version__,
        "torch_path": torch.__file__,
        "xpu_name": torch.xpu.get_device_name(0),
        "model_devices": sorted(devices),
        "energy_eV": energy,
        "forces_eV_per_A": forces,
        "qualification": "two-atom checkpoint inference smoke test; not scientific accuracy",
    }


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, MLIPBackendConfig]:
    parser = argparse.ArgumentParser(description=__doc__)
    add_mlip_arguments(parser)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stack-interval", type=int, default=90)
    args = parser.parse_args(argv)
    if args.mlip_config is None:
        parser.error("--mlip-config is required")
    if args.stack_interval <= 0:
        parser.error("--stack-interval must be positive")
    cfg = mlip_config_from_args(parser, args)
    if cfg.device != "xpu":
        parser.error(
            f"--mlip-config: XPU qualification requires device: xpu in the mlip block "
            f"(got {cfg.device!r} in {args.mlip_config})"
        )
    return args, cfg


def main(argv: list[str] | None = None) -> int:
    args, cfg = parse_args(argv)
    progress = Progress(args.output, cfg.backend)
    progress.stage("starting")
    faulthandler.enable()
    faulthandler.dump_traceback_later(args.stack_interval, repeat=True)
    faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
    try:
        result = qualify(cfg, progress)
    except Exception as error:
        traceback.print_exc()
        result = {
            "status": "FAILED",
            "backend": cfg.backend,
            "model": cfg.model_identifier(),
            "host": platform.node(),
            "error": f"{type(error).__name__}: {error}",
        }
    finally:
        faulthandler.cancel_dump_traceback_later()
    result["last_stage"] = progress.last_stage
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "PASSED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
