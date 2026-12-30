"""Run one calculator per GPU and keep it loaded between cascade tasks."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from matsim_agents.backends.mlip.pool import MLIPWorkerPool, WorkerSlot
from matsim_agents.execution.devices import child_mask_environment

_CASCADE_CACHE: dict[str, Any] = {}


def worker_count() -> int:
    requested = int(os.environ.get("MATSIM_CASCADE_WORKERS", "8"))
    if requested < 1:
        raise ValueError("MATSIM_CASCADE_WORKERS must be at least 1")
    if requested == 1:
        return 1
    try:
        import torch

        available = torch.cuda.device_count()
    except Exception:
        available = 0
    return min(requested, available) if available else 1


def pool() -> MLIPWorkerPool:
    n = worker_count()
    if n == 1:
        return MLIPWorkerPool()
    import torch

    mask = "ROCR_VISIBLE_DEVICES" if torch.version.hip else "CUDA_VISIBLE_DEVICES"
    slots = [
        WorkerSlot(i, child_mask_environment({mask: str(i)}, owner="cascade MLIP pool"))
        for i in range(n)
    ]
    return MLIPWorkerPool(slots)


def pool_for(potential, *, injected_calculator=None) -> MLIPWorkerPool:
    """GPU MLIP calculations are parallel; injected, CPU and EAM/FS work stays serial."""
    if (
        injected_calculator is not None
        or potential.backend != "mlip"
        or potential.mlip is None
        or potential.mlip.device != "cuda"
    ):
        return MLIPWorkerPool()
    return pool()


def cascade_task(payload_json: str) -> dict:
    from matsim_agents.workflows.radiation.cascade_study import run_task
    from matsim_agents.workflows.radiation.integrated import (
        DisplacementSpectrum,
        IntegratedCascadeConfig,
        build_calculator,
    )

    payload = json.loads(payload_json)
    cfg = IntegratedCascadeConfig.model_validate(payload["config"])
    key = payload["calculator_key"]
    cache = _CASCADE_CACHE.get(key)
    if cache is None:
        calculator, _ = build_calculator(cfg.potential)
        worker = (
            os.environ.get("ROCR_VISIBLE_DEVICES")
            or os.environ.get("CUDA_VISIBLE_DEVICES")
            or "cpu"
        )
        worker_dir = Path(payload["tasks_dir"]) / ".worker-calculators" / worker
        worker_dir.mkdir(parents=True, exist_ok=True)
        components = calculator.mixer.calcs if hasattr(calculator, "mixer") else (calculator,)
        for index, component in enumerate(components):
            component.directory = str(worker_dir / str(index))
        cache = {"calculators": {cfg.potential.short_range: calculator}, "spectrum": None}
        if payload["spectrum_file"]:
            source = DisplacementSpectrum.model_validate_json(
                Path(payload["spectrum_file"]).read_text()
            )
            cache["spectrum"] = source.spectrum
        _CASCADE_CACHE[key] = cache
    return run_task(
        payload["task"],
        cache["calculators"],
        Path(payload["tasks_dir"]),
        spectrum=cache["spectrum"],
    )


def probe(payload_json: str) -> dict:
    """Load the configured model on the worker's one visible device and run one force call."""
    import time

    from matsim_agents.workflows.radiation.cascade_study import build_cell
    from matsim_agents.workflows.radiation.integrated import (
        IntegratedCascadeConfig,
        build_calculator,
    )

    values = json.loads(payload_json)
    cfg = IntegratedCascadeConfig.model_validate(values["config"])
    started = time.monotonic()
    calculator, _ = build_calculator(cfg.potential)
    atoms = build_cell(cfg.material.element, cfg.material.lattice_parameter_A, 4, None, 7)
    atoms.calc = calculator
    forces = atoms.get_forces()
    base = calculator.mixer.calcs[0] if hasattr(calculator, "mixer") else calculator
    device = str(next(base.model.parameters()).device)
    return {
        "device": device,
        "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES"),
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
        "atoms": len(atoms),
        "force_max": float(abs(forces).max()),
        "load_and_eval_s": round(time.monotonic() - started, 3),
    }


def payload(cfg, task: dict, tasks_dir: Path, spectrum_file: Path | None, fingerprint: str) -> str:
    return json.dumps(
        {
            "config": cfg.model_dump(mode="json"),
            "task": task,
            "tasks_dir": str(tasks_dir),
            "spectrum_file": str(spectrum_file) if spectrum_file else None,
            "calculator_key": fingerprint,
        }
    )
