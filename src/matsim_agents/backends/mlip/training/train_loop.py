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

"""Epoch loop shared by the HydraGNN fine-tuners: train, validate, keep the best weights.

With ``checkpoint_path`` the loop writes a training checkpoint after every epoch, atomically:
model, optimizer, scheduler, RNG states, best weights so far and the next epoch. When the file
exists at start the loop resumes from it, so a job killed by the wall time continues where it
stopped. The checkpoint is removed once the run completes.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from matsim_agents.core.fileio import atomic_write_text
from matsim_agents.core.seeding import global_rng_state as _rng_state
from matsim_agents.core.seeding import restore_global_rng_state as _set_rng_state

log = logging.getLogger(__name__)

CHECKPOINT_VERSION = 2  # 2: early-stopping state (#179)


def _save_checkpoint(path: Path, payload: dict) -> None:
    import torch

    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)  # a kill during the write leaves the previous checkpoint intact


def train_keep_best(
    model,
    train_loader,
    val_loader,
    optimizer,
    loss_fn: Callable[[Any, Any], Any],
    *,
    dev: Any,
    epochs: int,
    n_train: int,
    n_val: int,
    train_mode: bool,
    scheduler=None,
    scheduler_step_on_validation: bool = False,
    early_stopping_patience: int | None = None,
    min_delta: float = 0.0,
    report: Any = None,
    grad_clip: float = 0.0,
    checkpoint_path: str | os.PathLike | None = None,
    checkpoint_key: dict | None = None,
) -> None:
    """Train for ``epochs`` and restore the weights with the lowest validation loss.

    On these small AL datasets the loss overfits well before the last epoch, so
    the best-validation checkpoint is kept rather than the final one. With
    ``train_mode=False`` the model stays in ``eval()`` during training, which
    keeps a frozen backbone's normalisation statistics fixed.

    ``checkpoint_key`` identifies the run (data, settings); a checkpoint written under another
    key is refused, so a resume never continues a different run.
    """
    import torch

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    epochs_completed = 0
    stop_reason = "max_epochs_reached"
    validation_history: list[float] = []
    learning_rate_history: list[float] = []
    epoch_history: list[dict] = []
    initial_validation_loss = None
    start = 0
    prior_wall_s = 0.0
    t0 = time.perf_counter()
    ckpt = Path(checkpoint_path) if checkpoint_path else None
    key = dict(checkpoint_key or {}, epochs=epochs, n_train=n_train, n_val=n_val)

    def physical_terms(terms):
        import math

        from ase.units import GPa

        units = {
            "energy": (getattr(loss_fn, "e_scale", 1.0) * 1000, "meV/atom"),
            "forces": (getattr(loss_fn, "f_scale", 1.0), "eV/angstrom"),
            "stress": (getattr(loss_fn, "s_scale", 1.0) / GPa, "GPa"),
            "shear_stress": (getattr(loss_fn, "sd_scale", 1.0) / GPa, "GPa"),
            "moments": (1.0, "muB"),
        }
        return {
            name: {
                "rmse": math.sqrt(max(total / max(count, 1), 0)) * units[name][0],
                "units": units[name][1],
                "components": count,
            }
            for name, (total, count) in terms.items()
            if name in units
        }

    if ckpt is not None and ckpt.is_file():
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        if saved.get("version") != CHECKPOINT_VERSION:
            raise ValueError(
                f"training checkpoint {ckpt} has format version {saved.get('version')}, "
                f"this trainer writes {CHECKPOINT_VERSION}; move it aside to start fresh"
            )
        if saved.get("key") != key:
            raise ValueError(
                f"training checkpoint {ckpt} belongs to another run "
                f"(key {saved.get('key')} != {key}); "
                "move it aside to start fresh"
            )
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None and saved.get("scheduler") is not None:
            scheduler.load_state_dict(saved["scheduler"])
        _set_rng_state(saved["rng"])
        best_val, best_state, best_epoch = (
            saved["best_val"],
            saved["best_state"],
            saved["best_epoch"],
        )
        epochs_without_improvement = saved.get("epochs_without_improvement", 0)
        epochs_completed = saved.get("epochs_completed", saved["next_epoch"])
        validation_history = list(saved.get("validation_history", []))
        learning_rate_history = list(saved.get("learning_rate_history", []))
        epoch_history = list(saved.get("epoch_history", []))
        initial_validation_loss = saved.get("initial_validation_loss")
        stop_reason = saved.get("stop_reason", stop_reason)
        prior_wall_s = float(saved.get("wall_time_s", 0.0))
        if report is not None:
            report.extra["resumed_wall_time_s"] = prior_wall_s
        start = saved["next_epoch"]
        if stop_reason == "validation_loss_plateau":
            start = epochs  # killed after an early stop: do not train past it
        log.info(
            "Resuming training at epoch %d/%d from %s (best so far: epoch %d, val=%.6f)",
            start + 1,
            epochs,
            ckpt,
            best_epoch,
            best_val,
        )
    # A loss_fn with ``last_terms`` and ``describe_terms`` (e.g. _LossSpec) gets its terms logged.
    describe = getattr(loss_fn, "describe_terms", None)

    # Terms are (sum, count) pairs, so the epoch value does not depend on the batching.
    def add_terms(sums):
        for key_, (total, count) in getattr(loss_fn, "last_terms", {}).items():
            s, c = sums.get(key_, (0.0, 0))
            sums[key_] = (s + total, c + count)

    if start == 0 and val_loader is not None:
        model.eval()
        initial_total = 0.0
        for batch in val_loader:
            batch = batch.to(dev)
            initial_total += float(loss_fn(model, batch).detach()) * batch.num_graphs
        initial_validation_loss = initial_total / max(n_val, 1)

    for epoch in range(start, epochs):
        model.train() if train_mode else model.eval()
        running = 0.0
        train_terms: dict = {}
        for batch in train_loader:
            batch = batch.to(dev)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model, batch)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], grad_clip
                )
            optimizer.step()
            if scheduler is not None and not scheduler_step_on_validation:
                scheduler.step()
            elif hasattr(scheduler, "batch_step"):
                scheduler.batch_step()
            running += float(loss.detach()) * batch.num_graphs
            add_terms(train_terms)
        train_mse = running / max(n_train, 1)
        val_msg = ""
        selection_mse = train_mse
        val_terms: dict = {}
        if val_loader is not None:
            model.eval()
            vrun = 0.0
            for batch in val_loader:
                batch = batch.to(dev)
                vloss = loss_fn(model, batch)
                vrun += float(vloss.detach()) * batch.num_graphs
                add_terms(val_terms)
            selection_mse = vrun / max(n_val, 1)
            val_msg = f" val={selection_mse:.6f}"
            validation_history.append(selection_mse)
        log.info("Epoch %d/%d: train=%.6f%s", epoch + 1, epochs, train_mse, val_msg)
        if describe is not None and train_terms:
            log.info("Epoch %d/%d terms: train %s", epoch + 1, epochs, describe(train_terms))
            if val_terms:
                log.info("Epoch %d/%d terms: val %s", epoch + 1, epochs, describe(val_terms))
        improved = selection_mse < best_val - min_delta
        if improved:
            best_val = selection_mse
            best_epoch = epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        epochs_completed = epoch + 1
        if scheduler is not None and scheduler_step_on_validation:
            if val_loader is None:
                raise ValueError("validation-stepped scheduler requires a validation loader")
            scheduler.step(selection_mse)
        learning_rate_history.append(float(optimizer.param_groups[0]["lr"]))
        if (
            early_stopping_patience is not None
            and val_loader is not None
            and epochs_without_improvement >= early_stopping_patience
        ):
            stop_reason = "validation_loss_plateau"
        epoch_history.append(
            {
                "epoch": epoch + 1,
                "training_loss": train_mse,
                "validation_loss": selection_mse if val_loader is not None else None,
                "training_terms": train_terms,
                "validation_terms": val_terms,
                "training_metrics": physical_terms(train_terms),
                "validation_metrics": physical_terms(val_terms),
                "training_terms_physical": describe(train_terms)
                if describe and train_terms
                else None,
                "validation_terms_physical": describe(val_terms)
                if describe and val_terms
                else None,
                "learning_rate": learning_rate_history[-1],
                "best_epoch": best_epoch,
                "improved": improved,
                "stop_reason": stop_reason if stop_reason == "validation_loss_plateau" else None,
            }
        )
        if ckpt is not None:
            _save_checkpoint(
                ckpt,
                {
                    "version": CHECKPOINT_VERSION,
                    "key": key,
                    "next_epoch": epoch + 1,
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "rng": _rng_state(),
                    "best_val": best_val,
                    "best_state": best_state,
                    "best_epoch": best_epoch,
                    "epochs_without_improvement": epochs_without_improvement,
                    "epochs_completed": epochs_completed,
                    "validation_history": validation_history,
                    "learning_rate_history": learning_rate_history,
                    "epoch_history": epoch_history,
                    "initial_validation_loss": initial_validation_loss,
                    "stop_reason": stop_reason,
                    "wall_time_s": prior_wall_s + time.perf_counter() - t0,
                },
            )
            atomic_write_text(
                ckpt.parent / "training-history.json",
                json.dumps(
                    {
                        "schema": "matsim-training-history/1",
                        "checkpoint_key": key,
                        "epochs": epoch_history,
                        "best_epoch": best_epoch,
                        "status": "running",
                        "stop_reason": stop_reason,
                    },
                    indent=2,
                )
                + "\n",
            )
        if stop_reason == "validation_loss_plateau":
            log.info(
                "Early stopping at epoch %d: validation loss did not improve by %.6g for %d epochs",
                epochs_completed,
                min_delta,
                early_stopping_patience,
            )
            break

    if val_loader is not None and best_state is None:
        raise RuntimeError(
            f"no finite validation loss in {epochs_completed} epochs "
            f"(last {validation_history[-1:]}): the fine-tune diverged; not saving its weights"
        )
    if best_state is not None:
        model.load_state_dict(best_state)
        log.info("Best epoch %d/%d: val=%.6f (restored for save)", best_epoch, epochs, best_val)
    if ckpt is not None:
        atomic_write_text(
            ckpt.parent / "training-history.json",
            json.dumps(
                {
                    "schema": "matsim-training-history/1",
                    "checkpoint_key": key,
                    "epochs": epoch_history,
                    "best_epoch": best_epoch,
                    "status": "completed",
                    "training_health": {
                        "epochs_completed": epochs_completed,
                        "initial_validation_loss": initial_validation_loss,
                        "best_validation_loss": best_val if val_loader is not None else None,
                        "improvement_over_initializer": (
                            initial_validation_loss - best_val
                            if initial_validation_loss is not None
                            else None
                        ),
                        "best_at_first_epoch": best_epoch == 1,
                    },
                    "stop_reason": stop_reason,
                },
                indent=2,
            )
            + "\n",
        )
    if report is not None:
        report.extra.update(
            {
                "best_validation_loss": best_val,
                "best_epoch": best_epoch,
                "epochs_completed": epochs_completed,
                "max_epochs": epochs,
                "stop_reason": stop_reason,
                "early_stopping_patience": early_stopping_patience,
                "early_stopping_min_delta": min_delta,
                "scheduler": type(scheduler).__name__ if scheduler is not None else None,
                "validation_history": validation_history,
                "learning_rate_history": learning_rate_history,
            }
        )
