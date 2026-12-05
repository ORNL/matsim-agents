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

"""Dry-run planning and analysis helpers for the E4 campaign."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from matsim_agents.execution.allocation import Allocation
from matsim_agents.execution.placement import ResourcePlan
from matsim_agents.execution.presets import get_preset

ROOT = Path(__file__).resolve().parents[2]
FACILITIES = {
    "aurora": ("pbs", "aurora"),
    "frontier": ("slurm", "frontier"),
    "perlmutter": ("slurm", "perlmutter-gpu"),
}


def load_config(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("E4 config must be an object")
    return value


def resource_counts(
    nodes: int, config: dict[str, Any], *, consistency: bool = False
) -> dict[str, int]:
    if nodes < 3:
        raise ValueError("complete E4 placement needs at least one node per service pool")
    if consistency:
        counts = {"llm": 1, "mlip": 1, "dft": nodes - 2}
    else:
        llm = max(1, math.ceil(nodes / 32))
        mlip = max(1, math.ceil(nodes / 16))
        counts = {"llm": llm, "mlip": mlip, "dft": nodes - llm - mlip}
    if counts["dft"] < 1 or sum(counts.values()) != nodes:
        raise ValueError(f"resource profile does not fit {nodes} nodes: {counts}")
    return counts


def resolve_resource_profile(
    facility: str, nodes: int, config: dict[str, Any], *, consistency: bool = False
) -> dict[str, Any]:
    if facility not in FACILITIES:
        raise ValueError(f"unsupported facility: {facility}")
    scheduler, preset = FACILITIES[facility]
    geometry = get_preset(preset).geometry
    counts = resource_counts(nodes, config, consistency=consistency)
    llm_servers = [
        {
            "name": f"e4-llm-{i:02d}",
            "kind": "managed-vllm",
            "model": "E4_MODEL_PENDING",
            "nodes": 1,
            "devices": "all",
            "tensor_parallel_size": geometry.devices_per_node,
        }
        for i in range(counts["llm"])
    ]
    resources = {
        "preset": preset,
        "pools": {
            "llm": {"nodes": counts["llm"], "devices": "all", "servers": llm_servers},
            "mlip": {"nodes": counts["mlip"], "devices": "all", "max_concurrent": counts["mlip"]},
            "dft": {
                "nodes": "rest",
                "devices": "all",
                "nodes_per_job": 1,
                "ranks_per_device": 1,
                "threads_per_rank": max(1, geometry.cores_per_node // geometry.devices_per_node),
                "max_concurrent": counts["dft"],
            },
        },
    }
    plan = ResourcePlan.model_validate(resources)
    allocation = Allocation(
        scheduler=scheduler, nodes=tuple(f"e4-{facility}-{i:04d}" for i in range(nodes))
    )
    placement = plan.resolve(allocation)
    if placement.idle or any(pool.device_count == 0 for pool in placement.pools.values()):
        raise ValueError(f"resource placement leaves an empty/idle pool: {placement.warnings}")
    return {
        "counts": counts,
        "logical_devices_per_node": geometry.devices_per_node,
        "physical_gpu_packages_per_node": geometry.devices_per_node / geometry.devices_per_gpu,
        "device_unit": geometry.device_kind,
        "logical_devices_total": nodes * geometry.devices_per_node,
        "physical_gpu_packages_total": nodes * geometry.devices_per_node / geometry.devices_per_gpu,
        "idle_devices": 0,
        "placement": placement.model_dump(mode="json"),
    }


def build_run_matrix(config: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    scaling = config["scaling"]
    for experiment in ("strong", "weak"):
        for nodes in scaling["node_points"]:
            profile = resolve_resource_profile("aurora", nodes, config)
            for repetition in range(1, scaling["repetitions_per_point"] + 1):
                rows.append(
                    {
                        "run_id": f"e4-{experiment}-n{nodes}-r{repetition:02d}",
                        "experiment": experiment,
                        "facility": "aurora",
                        "nodes": nodes,
                        "repetition": repetition,
                        "workload_tasks": scaling["strong_workload_task_count"]
                        if experiment == "strong"
                        else None,
                        "tasks_per_node": scaling["weak_workload_tasks_per_node"]
                        if experiment == "weak"
                        else None,
                        "llm_nodes": profile["counts"]["llm"],
                        "mlip_nodes": profile["counts"]["mlip"],
                        "dft_nodes": profile["counts"]["dft"],
                        "device_unit": profile["device_unit"],
                        "logical_devices_total": profile["logical_devices_total"],
                        "physical_gpu_packages_total": profile["physical_gpu_packages_total"],
                        "resource_placement_json": json.dumps(profile["placement"], sort_keys=True),
                        "authorization": "not_authorized",
                        "status": "blocked_pending_gate_2_and_workload_sizing",
                    }
                )
    consistency = config["consistency"]
    for facility in consistency["facilities"]:
        nodes = consistency["proposed_nodes_per_facility"]
        profile = resolve_resource_profile(facility, nodes, config, consistency=True)
        for repetition in range(1, consistency["repetitions_per_facility"] + 1):
            rows.append(
                {
                    "run_id": f"e4-consistency-{facility}-n{nodes}-r{repetition:02d}",
                    "experiment": "consistency",
                    "facility": facility,
                    "nodes": nodes,
                    "repetition": repetition,
                    "workload_tasks": 1,
                    "tasks_per_node": None,
                    "llm_nodes": profile["counts"]["llm"],
                    "mlip_nodes": profile["counts"]["mlip"],
                    "dft_nodes": profile["counts"]["dft"],
                    "device_unit": profile["device_unit"],
                    "logical_devices_total": profile["logical_devices_total"],
                    "physical_gpu_packages_total": profile["physical_gpu_packages_total"],
                    "resource_placement_json": json.dumps(profile["placement"], sort_keys=True),
                    "authorization": "not_authorized",
                    "status": "blocked_pending_gate_1_and_gate_3",
                }
            )
    ids = [row["run_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("E4 run IDs are not unique")
    return rows


def validate_measurement(record: dict[str, Any]) -> list[str]:
    required = {
        "run_id",
        "experiment",
        "facility",
        "nodes",
        "repetition",
        "workload_hash",
        "attempted_tasks",
        "valid_tasks",
        "failed_tasks",
        "application_makespan_seconds",
        "allocation_seconds",
        "source_commit",
        "science_config_sha256",
        "resource_config_sha256",
    }
    missing = required - set(record)
    errors = [f"missing field {field}" for field in sorted(missing)]
    if missing:
        return errors
    for field in ("nodes", "repetition", "attempted_tasks", "valid_tasks", "failed_tasks"):
        if not isinstance(record[field], int) or record[field] < 0:
            errors.append(f"{field} must be a nonnegative integer")
    if "planned_tasks" in record and (
        not isinstance(record["planned_tasks"], int) or record["planned_tasks"] < 0
    ):
        errors.append("planned_tasks must be a nonnegative integer")
    if "total_ionic_steps" in record and (
        not isinstance(record["total_ionic_steps"], int) or record["total_ionic_steps"] < 0
    ):
        errors.append("total_ionic_steps must be a nonnegative integer")
    for field in ("application_makespan_seconds", "allocation_seconds"):
        if (
            not isinstance(record[field], (int, float))
            or not math.isfinite(record[field])
            or record[field] <= 0
        ):
            errors.append(f"{field} must be finite and positive")
    if record["valid_tasks"] + record["failed_tasks"] > record["attempted_tasks"]:
        errors.append("valid_tasks + failed_tasks exceeds attempted_tasks")
    if record["valid_tasks"] > record["attempted_tasks"]:
        errors.append("valid_tasks exceeds attempted_tasks")
    return errors


def _combine_strong_segments(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    ungrouped = []
    for record in records:
        if record.get("segment_group_id") and record.get("segment_count", 1) > 1:
            key = (
                record["segment_group_id"],
                record.get("facility", "unknown"),
                record["material_class"],
                record["experiment"],
                record["nodes"],
                record["repetition"],
                record["workload_hash"],
            )
            grouped.setdefault(key, []).append(record)
        else:
            ungrouped.append(record)
    combined = list(ungrouped)
    for segment_records in grouped.values():
        first = dict(segment_records[0])
        first["segment_ids"] = sorted({record["segment_id"] for record in segment_records})
        first["segments_completed"] = len(first["segment_ids"])
        for field in ("attempted_tasks", "valid_tasks", "failed_tasks", "total_ionic_steps"):
            first[field] = sum(record.get(field, 0) for record in segment_records)
        for field in ("application_makespan_seconds", "allocation_seconds"):
            first[field] = sum(record[field] for record in segment_records)
        first["task_execution_seconds"] = [
            seconds
            for record in segment_records
            for seconds in record.get("task_execution_seconds", [])
        ]
        first["completed_calculation_ids"] = sorted(
            {
                calc_id
                for record in segment_records
                for calc_id in record.get("completed_calculation_ids", [])
            }
        )
        first["failed_calculation_ids"] = sorted(
            {
                calc_id
                for record in segment_records
                for calc_id in record.get("failed_calculation_ids", [])
            }
        )
        first["segment_id"] = "combined"
        combined.append(first)
    return combined


def analyze_scaling(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = _combine_strong_segments(records)
    for index, record in enumerate(records):
        errors = validate_measurement(record)
        if errors:
            raise ValueError(f"measurement {index}: {'; '.join(errors)}")
    results: list[dict[str, Any]] = []

    def complete(record: dict[str, Any]) -> bool:
        planned = record.get("planned_tasks", record["attempted_tasks"])
        return record["valid_tasks"] == planned and record["failed_tasks"] == 0

    # Facilities differ in hardware, so each one gets its own baseline and series.
    def facility(record: dict[str, Any]) -> str:
        return str(record.get("facility", "unknown"))

    groups = sorted(
        {(facility(r), r["experiment"], r.get("material_class", "unclassified")) for r in records}
    )
    for site, experiment, material_class in groups:
        if experiment not in {"strong", "weak"}:
            continue
        subset = [
            r
            for r in records
            if facility(r) == site
            and r["experiment"] == experiment
            and r.get("material_class", "unclassified") == material_class
        ]
        if not subset:
            continue
        if experiment == "strong":
            if len({r["workload_hash"] for r in subset}) != 1:
                raise ValueError("strong-scaling workload hashes differ")
            if len({r.get("planned_tasks", r["attempted_tasks"]) for r in subset}) != 1:
                raise ValueError("strong-scaling planned task counts differ")
        else:
            per_node = {r.get("planned_tasks", r["attempted_tasks"]) / r["nodes"] for r in subset}
            if len(per_node) != 1:
                raise ValueError("weak-scaling attempted tasks per node are not constant")
        baseline_nodes = min((r["nodes"] for r in subset), default=None)
        baseline = None
        if experiment == "strong":
            baseline_rows = [r for r in subset if r["nodes"] == baseline_nodes and complete(r)]
            if baseline_rows:
                baseline = statistics.median(
                    r["application_makespan_seconds"] for r in baseline_rows
                )
        else:
            baseline_rows = [r for r in subset if r["nodes"] == baseline_nodes and complete(r)]
            if baseline_rows:
                baseline = statistics.median(
                    r["valid_tasks"] / r["application_makespan_seconds"] / r["nodes"]
                    for r in baseline_rows
                )
        for nodes in sorted({r["nodes"] for r in subset}):
            point = [r for r in subset if r["nodes"] == nodes]
            valid = [r for r in point if complete(r)]
            times = [r["application_makespan_seconds"] for r in valid]
            median_time = statistics.median(times) if times else None
            throughput = (
                statistics.median(
                    r["valid_tasks"] / r["application_makespan_seconds"] for r in point
                )
                if point
                else None
            )
            speedup = (
                baseline / median_time
                if experiment == "strong" and baseline and median_time
                else None
            )
            efficiency = (
                speedup / (nodes / baseline_nodes)
                if speedup is not None and baseline_nodes
                else None
            )
            weak_efficiency = (
                (throughput / nodes) / baseline
                if experiment == "weak" and baseline and all(complete(record) for record in point)
                else None
            )
            allocation_node_hours = sum(r["nodes"] * r["allocation_seconds"] / 3600 for r in point)
            task_times = [
                seconds for record in point for seconds in record.get("task_execution_seconds", [])
            ]
            task_time_mean = statistics.mean(task_times) if task_times else None
            workload_imbalance = (
                max(task_times) / task_time_mean if task_times and task_time_mean else None
            )
            results.append(
                {
                    "facility": site,
                    "experiment": experiment,
                    "material_class": material_class,
                    "nodes": nodes,
                    "repetitions": len(point),
                    "fully_valid_repetitions": len(valid),
                    "median_makespan_seconds": median_time,
                    "median_valid_task_throughput_per_second": throughput,
                    "speedup": speedup,
                    "efficiency": efficiency,
                    "weak_efficiency": weak_efficiency,
                    "attempted_tasks": sum(r["attempted_tasks"] for r in point),
                    "planned_tasks": sum(
                        r.get("planned_tasks", r["attempted_tasks"]) for r in point
                    ),
                    "valid_tasks": sum(r["valid_tasks"] for r in point),
                    "failed_tasks": sum(r["failed_tasks"] for r in point),
                    "total_ionic_steps": sum(r.get("total_ionic_steps", 0) for r in point),
                    "workload_imbalance_max_over_mean": workload_imbalance,
                    "task_failure_rate": (
                        sum(r["failed_tasks"] for r in point)
                        / sum(r["attempted_tasks"] for r in point)
                        if sum(r["attempted_tasks"] for r in point)
                        else None
                    ),
                    "allocated_node_hours": allocation_node_hours,
                }
            )
    return results
