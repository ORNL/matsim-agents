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

"""One loaded MLIP calculator behind the callables the science modules take.

The model is loaded once and shared. ASE calculators recompute whenever positions, cell or
numbers change, so sharing one instance across structures is safe. Every call is counted,
and non-finite energies or forces are reported as failures instead of being passed on.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from ase import Atoms
from ase.optimize import BFGS, FIRE, LBFGS

from matsim_agents.core.site_moments import MagneticMomentsError
from matsim_agents.workflows.materials_properties.config import RelaxSettings

_OPTIMIZERS = {"BFGS": BFGS, "FIRE": FIRE, "LBFGS": LBFGS}


class ModelCalls:
    def __init__(self, calc_factory: Callable[[], Any], relax: RelaxSettings) -> None:
        self._factory = calc_factory
        self._calc: Any = None
        self.relax_settings = relax
        self.energy_calls = 0
        self.force_calls = 0
        self.relaxations = 0
        self.plateau_relaxations = 0
        self.failures = 0

    def calculator(self) -> Any:
        if self._calc is None:
            self._calc = self._factory()
        return self._calc

    def _attach(self, atoms: Atoms) -> Atoms:
        probe = atoms.copy()
        probe.calc = self.calculator()
        return probe

    def energy(self, atoms: Atoms) -> tuple[float, bool]:
        self.energy_calls += 1
        try:
            e = float(self._attach(atoms).get_potential_energy())
        except MagneticMomentsError:
            raise
        except Exception:  # noqa: BLE001 - a failed model call is data, not a crash
            self.failures += 1
            return float("nan"), False
        if not np.isfinite(e):
            self.failures += 1
            return e, False
        return e, True

    def forces(self, atoms: Atoms) -> tuple[np.ndarray, bool]:
        self.force_calls += 1
        try:
            f = np.asarray(self._attach(atoms).get_forces(), float)
        except MagneticMomentsError:
            raise
        except Exception:  # noqa: BLE001
            self.failures += 1
            return np.full((len(atoms), 3), np.nan), False
        ok = bool(np.all(np.isfinite(f)))
        self.failures += not ok
        return f, ok

    def relax(self, atoms: Atoms) -> tuple[Atoms, float, bool]:
        """Fixed-cell relaxation keeping the structure's constraints (the model has no stress).

        With ``energy_plateau_meV_atom`` set, a run that misses ``fmax`` but whose energy over
        the last ``plateau_window`` steps varies less than that band is accepted, and the
        lowest-energy structure of the window is returned.
        """
        self.relaxations += 1
        work = self._attach(atoms)
        s = self.relax_settings
        trace: list[tuple[float, np.ndarray]] = []

        def record() -> None:
            trace.append((float(work.get_potential_energy()), work.get_positions().copy()))

        try:
            opt = _OPTIMIZERS[s.optimizer](work, logfile=None)
            if s.energy_plateau_meV_atom is not None:
                opt.attach(record, interval=1)
            converged = bool(opt.run(fmax=s.fmax_eV_A, steps=s.max_steps))
            if not converged and len(trace) >= s.plateau_window:
                window = trace[-s.plateau_window :]
                energies = [e for e, _ in window]
                band = (max(energies) - min(energies)) / len(work) * 1e3
                if np.isfinite(band) and band <= s.energy_plateau_meV_atom:
                    work.set_positions(window[int(np.argmin(energies))][1])
                    converged = True
                    self.plateau_relaxations += 1
            energy = float(work.get_potential_energy())
        except MagneticMomentsError:
            raise
        except Exception:  # noqa: BLE001
            self.failures += 1
            return atoms.copy(), float("nan"), False
        ok = converged and bool(np.isfinite(energy))
        out = work.copy()
        out.calc = None
        return out, energy, ok

    def factory(self) -> Any:
        """Calculator factory for MD: the shared instance."""
        return self.calculator()

    def counts(self) -> dict[str, int]:
        return {
            "energy_calls": self.energy_calls,
            "force_calls": self.force_calls,
            "relaxations": self.relaxations,
            "plateau_relaxations": self.plateau_relaxations,
            "failures": self.failures,
        }


__all__ = ["ModelCalls"]
