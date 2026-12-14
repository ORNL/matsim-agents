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

"""Quantum ESPRESSO ``pw.x`` backend (single-point SCF for AL labelling).

Reuses :mod:`matsim_agents.backends.dft.qe_relax` to write the input deck (with
``calculation='scf'`` so we get one SCF per call, no geometry steps) and
parses the resulting ``pw.out`` with ASE's ``espresso-out`` reader, which
gives us ``Atoms`` plus a SinglePointCalculator carrying energy, forces, and
stress.

When ``QEBackendConfig.pw_template`` is set, the namelist section is taken
verbatim from that file (analogous to VASP's INCAR template) and only the
structure-dependent cards are appended programmatically.

Energy / force / stress units returned to the caller match those of the VASP
backend (eV, eV/Å, eV/Å³) so the rest of the AL loop never has to special-
case the backend.
"""

from __future__ import annotations

import io
import logging
import math
import os
import re
import subprocess
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ase.io import read as ase_read

from matsim_agents.backends.dft import (
    qe_checkpoint,
    qe_fm_collapse,
    qe_scf_fallback,
    qe_warm_start,
)
from matsim_agents.backends.dft.base import DFTJobSpec, DFTResult
from matsim_agents.backends.dft.launch_env import LAUNCHER_NPOOL_ENV, dft_timeout_sec, with_npool
from matsim_agents.backends.dft.process import TIMEOUT_RETURN_CODE
from matsim_agents.backends.dft.qe_relax import (
    QESettings,
    recommend_settings,
    write_pw_input,
)
from matsim_agents.backends.dft.qe_sidecars import write_outcome, write_workload
from matsim_agents.core.qe_output import qe_collinear_site_moments, qe_spin_mode

if TYPE_CHECKING:
    from matsim_agents.backends.dft.config import QEBackendConfig

log = logging.getLogger(__name__)


class QEBackend:
    """DFTBackend implementation for Quantum ESPRESSO ``pw.x``."""

    name = "qe"

    def __init__(self, cfg: QEBackendConfig) -> None:
        self.cfg = cfg
        # MATSIM_DFT_TIMEOUT_SEC (when set) replaces the configured timeout; see launch_env.
        self.timeout_sec = dft_timeout_sec(cfg.timeout_sec)

    # ----- input prep -------------------------------------------------------

    def _settings_for(self, atoms) -> QESettings:
        """Build a per-job QESettings from cfg + composition-aware defaults."""
        cfg = self.cfg
        # A completely pinned protocol must not depend on pseudopotential autodetection.
        if (
            cfg.ecutwfc_ry is not None
            and cfg.ecutrho_ry is not None
            and cfg.kpts is not None
            and cfg.occupations is not None
            and cfg.pseudopotentials
        ):
            s = QESettings(pseudo_dir=str(cfg.pseudo_dir))
        else:
            s = recommend_settings(atoms, str(cfg.pseudo_dir))
        s.calculation = "scf"  # AL only needs a single SCF; never relax here
        if cfg.ecutwfc_ry is not None:
            s.ecutwfc_ry = cfg.ecutwfc_ry
        if cfg.ecutrho_ry is not None:
            s.ecutrho_ry = cfg.ecutrho_ry
        if cfg.kpts is not None:
            s.kpts = tuple(cfg.kpts)  # type: ignore[assignment]
        if cfg.koffset is not None:
            s.koffset = tuple(cfg.koffset)  # type: ignore[assignment]
        if cfg.occupations is not None:
            s.occupations = cfg.occupations
        s.smearing = cfg.smearing
        s.degauss_ry = cfg.degauss_ry
        if cfg.pseudopotentials:
            s.pseudopotentials = dict(cfg.pseudopotentials)
        if cfg.pseudo_manifest is not None:
            from matsim_agents.backends.dft.pseudo_validation import load_manifest

            s.pseudo_manifest = load_manifest(cfg.pseudo_manifest)
        s.functional = cfg.functional
        s.cutoff_override_reason = cfg.cutoff_override_reason
        species = set(atoms.get_chemical_symbols())
        s.hubbard_u_eV = {key: value for key, value in cfg.hubbard_u_eV.items() if key in species}
        s.hubbard_manifold = {
            key: value for key, value in cfg.hubbard_manifold.items() if key in species
        }
        s.hubbard_projector = cfg.hubbard_projector
        if cfg.extra_control:
            s.extra_control = {**s.extra_control, **cfg.extra_control}
        if cfg.extra_system:
            s.extra_system = {**s.extra_system, **cfg.extra_system}
        if cfg.extra_electrons:
            s.extra_electrons = {**s.extra_electrons, **cfg.extra_electrons}
        return s

    # ----- layout -----------------------------------------------------------

    def kpoints_for(self, spec: DFTJobSpec):
        """The k-points pw.x will use for *spec*, from the input this backend writes for it."""
        import tempfile

        from matsim_agents.execution.qe_layout import kpoints_of_input

        with tempfile.TemporaryDirectory(prefix="qe-layout-") as scratch:
            probe = DFTJobSpec(
                job_id=spec.job_id,
                atoms=spec.atoms,
                work_dir=scratch,
                magnetic_config=spec.magnetic_config,
            )
            input_path = os.path.join(scratch, "pw.in")
            self._write_input(probe, input_path, fallback=False)
            return kpoints_of_input(Path(input_path).read_text())

    # ----- run --------------------------------------------------------------

    def _render_input(self, spec: DFTJobSpec, input_path: str, fallback: bool) -> None:
        """Write ``pw.in`` for ``spec`` and the ``workload.json`` sidecar that describes it."""
        self._write_input(spec, input_path, fallback)
        self._write_workload(spec)

    def _write_workload(self, spec: DFTJobSpec) -> None:
        try:
            write_workload(
                spec.work_dir, calc_id=spec.job_id, launch=spec.launch, layout=spec.layout
            )
        except Exception as exc:  # noqa: BLE001 - a sidecar must never fail the calculation
            log.warning("%s: workload.json not written: %s", spec.job_id, exc)

    def _write_input(self, spec: DFTJobSpec, input_path: str, fallback: bool) -> None:
        """Write ``pw.in`` for ``spec``; with ``fallback``, with the SCF fallback mixing."""
        cfg = self.cfg
        if cfg.pw_template is not None:
            _write_pw_from_template(
                template_path=cfg.pw_template,
                atoms=spec.atoms,
                pseudo_dir=str(cfg.pseudo_dir),
                kpts=tuple(cfg.kpts) if cfg.kpts is not None else (1, 1, 1),
                koffset=tuple(cfg.koffset) if cfg.koffset is not None else (0, 0, 0),
                pseudopotentials=dict(cfg.pseudopotentials) if cfg.pseudopotentials else None,
                input_path=input_path,
                prefix="pwscf",
                outdir="./tmp",
                magnetic_config=spec.magnetic_config,
                pseudo_manifest=cfg.pseudo_manifest,
                functional=cfg.functional,
                cutoff_override_reason=cfg.cutoff_override_reason,
            )
        else:
            settings = self._settings_for(spec.atoms)
            write_pw_input(
                spec.atoms,
                settings,
                input_path,
                prefix="pwscf",
                outdir="./tmp",
                magnetic_config=spec.magnetic_config,
            )
        if not fallback:
            return
        text = qe_scf_fallback.apply(Path(input_path).read_text(), cfg.scf_fallback)
        if (
            not cfg.checkpoint.enabled
            and cfg.scf_fallback.reuse_density
            and qe_checkpoint.saved_density(spec.work_dir, text)
        ):
            # With checkpointing, qe_checkpoint.prepare adds it (a managed key).
            text = qe_checkpoint.set_keys(text, "electrons", {"startingpot": "'file'"})
        Path(input_path).write_text(text)

    def _fallback_on_entry(self, spec: DFTJobSpec, stdout_path: str) -> tuple[str | None, bool]:
        """(fallback description, whether its phase must be begun) for a run started now.

        The fallback is in use when the checkpoint already records its phase, or when the output
        a previous job left shows a collapse or an unconverged SCF.
        """
        cfg = self.cfg
        if cfg.checkpoint.enabled:
            phase = qe_checkpoint.current_phase(spec.work_dir)
            if phase is not None and phase["name"] == qe_scf_fallback.PHASE:
                return str(phase["reason"]), False  # begin_phase stored the description
        if not os.path.isfile(stdout_path):
            return None, False
        with open(stdout_path, errors="replace") as f:
            reason = qe_scf_fallback.trigger(f.read(), spec.magnetic_config, cfg.fm_collapse)
        if reason is None:
            return None, False
        return qe_scf_fallback.describe(cfg.scf_fallback, f"{reason} (previous run)"), True

    def _begin_fallback(self, spec: DFTJobSpec, input_path: str, fallback: str) -> None:
        cfg = self.cfg
        self._render_input(spec, input_path, fallback=True)
        if cfg.checkpoint.enabled:
            qe_checkpoint.begin_phase(
                spec.work_dir,
                input_path,
                qe_scf_fallback.PHASE,
                reason=fallback,
                reuse_density=cfg.scf_fallback.reuse_density,
            )

    def run_one(self, spec: DFTJobSpec) -> DFTResult:
        result = self._run_one(spec)
        try:
            write_outcome(
                spec.work_dir,
                calc_id=spec.job_id,
                return_code=result.return_code,
                wall_time_sec=result.wall_time_sec,
            )
        except Exception as exc:  # noqa: BLE001 - a sidecar must never fail the calculation
            log.warning("%s: outcome.json not written: %s", spec.job_id, exc)
        return result

    def _run_one(self, spec: DFTJobSpec) -> DFTResult:
        cfg = self.cfg
        launch = spec.require_launch()
        timeout_sec = dft_timeout_sec(cfg.timeout_sec)  # MATSIM_DFT_TIMEOUT_SEC, when set
        os.makedirs(spec.work_dir, exist_ok=True)

        input_path = os.path.join(spec.work_dir, "pw.in")
        stdout_path = os.path.join(spec.work_dir, "pw.out")
        # A spin-polarized SCF that collapsed or did not converge is rerun once with the
        # fallback mixing (qe_scf_fallback); a later job continues the fallback.
        use_fallback = cfg.scf_fallback.enabled and qe_scf_fallback.applies_to(spec.magnetic_config)
        fallback, begin = (
            self._fallback_on_entry(spec, stdout_path) if use_fallback else (None, False)
        )
        if begin:
            self._begin_fallback(spec, input_path, fallback)
        else:
            self._render_input(spec, input_path, fallback=fallback is not None)

        # Wrapper contract:
        #   <work_dir> <pw_bin> <input_file> <nodes> <ranks_per_node> <threads_per_rank>
        argv = [
            "bash",
            str(cfg.pw_wrapper),
            spec.work_dir,
            str(cfg.pw_bin),
            input_path,
            *launch.wrapper_args(),
        ]

        # The checkpoint deadline is read from the environment pw.x is launched with.
        env = with_npool(launch.environment())  # QE_NPOOL from MATSIM_DFT_NPOOL, if set
        if spec.layout is not None:
            env[LAUNCHER_NPOOL_ENV] = str(spec.layout.npool)  # size-aware layout wins
        exit_files = [
            os.path.join(spec.work_dir, "pwscf.EXIT"),
            os.path.join(spec.work_dir, "tmp", "pwscf.EXIT"),
        ]
        donor = None
        # A run with checkpoint history resumes or restarts on its own: a donor's save dir there
        # would be taken for its restart state (restart_mode='restart' reloads its coordinates).
        first_launch = not cfg.checkpoint.enabled or qe_checkpoint.load_state(spec.work_dir) is None
        # Also with warm_start now off: an earlier warm launch may have left a donor's state.
        if not first_launch:
            try:
                if qe_warm_start.discard_unused_donor_state(
                    spec.work_dir, Path(input_path).read_text()
                ):
                    log.warning("%s: earlier warm launch saved nothing; cold start", spec.job_id)
            except Exception as exc:  # noqa: BLE001 - leave the state to checkpoint.prepare
                log.warning("%s: donor state check skipped: %s", spec.job_id, exc)
        if cfg.warm_start.enabled and fallback is None and first_launch:
            try:
                donor = qe_warm_start.claim(
                    spec.work_dir,
                    Path(input_path).read_text(),
                    cfg.warm_start,
                    ranks=launch.node_count * launch.ranks_per_node,
                    npool=int(env.get(LAUNCHER_NPOOL_ENV) or 1),
                )
            except Exception as exc:  # noqa: BLE001 - no donor: cold start
                log.warning("%s: warm start skipped: %s", spec.job_id, exc)
        warm_note = (
            f"warm start from {donor.work_dir} (RMS displacement {donor.rms_displacement_A:.3f} A)"
            if donor is not None
            else None
        )
        warm_pending = donor is not None
        result: DFTResult | None = None
        # One launch per checkpoint segment. A segment that stopped at checkpoint.segment_sec is
        # relaunched here, in the same job, from its saved state (qe_checkpoint.relaunch_in_place).
        while True:
            # A ferromagnetic start is watched and stopped once its total moment has collapsed;
            # the fallback itself is not watched (its collapsed state is the label).
            watch_fm = (
                fallback is None
                and cfg.fm_collapse.enabled
                and qe_fm_collapse.is_ferromagnetic_start(spec.magnetic_config)
            )
            plan = None
            if cfg.checkpoint.enabled:
                try:
                    plan = qe_checkpoint.prepare(
                        spec.work_dir, input_path, cfg.checkpoint, timeout_sec, environ=env
                    )
                except qe_checkpoint.CheckpointError as exc:
                    if result is not None:
                        # A capped segment stopped with saved state; a later job resumes it.
                        result.notes = f"{result.notes}; not relaunched in this job: {exc}"
                        return result
                    return DFTResult(
                        backend=self.name,
                        work_dir=os.path.abspath(spec.work_dir),
                        return_code=-1,
                        converged=False,
                        energy_eV=None,
                        forces_eV_per_A=None,
                        stress_eV_per_A3=None,
                        n_atoms=len(spec.atoms),
                        wall_time_sec=0.0,
                        final_atoms=None,
                        magmoms_muB=None,
                        notes=f"checkpoint refused: {exc}",
                        scf_fallback=fallback,
                    )

            # Only the first launch starts from the donor; later segments use their own state.
            warm = warm_pending and (plan is None or not plan.restart)
            warm_pending = False
            if warm:
                text = Path(input_path).read_text()
                Path(input_path).write_text(
                    qe_checkpoint.set_keys(text, "electrons", qe_warm_start.warm_keys())
                )
                self._write_workload(spec)  # its input hash must match the pw.in that runs

            t0 = time.time()
            timed_out = False
            collapse = None
            if watch_fm:
                rc, timed_out, collapse = qe_fm_collapse.run_watched(
                    argv,
                    cwd=spec.work_dir,
                    stdout_path=stdout_path,
                    timeout_sec=timeout_sec,
                    env=env,
                    cfg=cfg.fm_collapse,
                    exit_files=exit_files,
                )
            else:
                with open(stdout_path, "w") as logf:
                    try:
                        proc = subprocess.run(
                            argv,
                            cwd=spec.work_dir,
                            stdout=logf,
                            stderr=subprocess.STDOUT,
                            timeout=timeout_sec,
                            check=False,
                            env=env,
                        )
                        rc = proc.returncode
                    except subprocess.TimeoutExpired:
                        rc, timed_out = TIMEOUT_RETURN_CODE, True
            elapsed = time.time() - t0

            result = _parse_pw_out(
                stdout_path=stdout_path,
                work_dir=spec.work_dir,
                return_code=rc,
                elapsed_sec=elapsed,
                backend_name=self.name,
            )
            result.scf_fallback = fallback
            if collapse is not None:
                result.converged = False
            status = None
            if plan is not None:
                status = qe_checkpoint.finish(plan, rc, timed_out=timed_out)
                if status != "done":
                    result.converged = False
                note = qe_checkpoint.status_note(plan, status)
                result.notes = f"{result.notes}; {note}" if result.notes else note
            if warm:
                result.notes = f"{result.notes}; {warm_note}" if result.notes else warm_note
                with open(stdout_path, errors="replace") as f:
                    stopped = qe_checkpoint.was_stopped(f.read())
                if rc != 0 and not timed_out and not stopped and collapse is None:
                    # The donor's state could not be used: start this run cold.
                    log.warning("%s: warm-started pw.x failed (rc %s); cold start", spec.job_id, rc)
                    os.replace(stdout_path, f"{stdout_path}.warm")
                    import shutil

                    shutil.rmtree(
                        qe_warm_start._save_dir(Path(spec.work_dir), Path(input_path).read_text()),
                        ignore_errors=True,
                    )
                    donor = None
                    warm_note = None
                    self._render_input(spec, input_path, fallback=fallback is not None)
                    continue
            reason = None
            if use_fallback and fallback is None and not result.converged:
                if collapse is not None:
                    reason = collapse.note(cfg.fm_collapse)
                else:
                    with open(stdout_path, errors="replace") as f:
                        reason = qe_scf_fallback.trigger(
                            f.read(), spec.magnetic_config, cfg.fm_collapse
                        )
            if reason is not None:
                fallback = qe_scf_fallback.describe(cfg.scf_fallback, reason)
                note = f"{fallback}; relaunched with the fallback mixing"
                result.notes = f"{result.notes}; {note}" if result.notes else note
                if plan is None:
                    os.replace(stdout_path, f"{stdout_path}.primary")
                self._begin_fallback(spec, input_path, fallback)
                continue
            if plan is None or not qe_checkpoint.relaunch_in_place(plan, status):
                return result


# --------------------------------------------------------------------------- #
# Output parsing (eV / eV·Å⁻¹ / eV·Å⁻³)                                       #
# --------------------------------------------------------------------------- #


def _parse_pw_out(
    stdout_path: str,
    work_dir: str,
    return_code: int,
    elapsed_sec: float,
    backend_name: str,
) -> DFTResult:
    """Use ASE's espresso-out reader to extract energy/forces/stress."""
    import numpy as np

    energy: float | None = None
    forces: Any | None = None
    stress: Any | None = None
    final_atoms = None
    converged = False
    notes_list: list[str] = []
    n_atoms: int | None = None
    magmoms = None

    if not os.path.isfile(stdout_path) or os.path.getsize(stdout_path) == 0:
        notes_list.append("pw.out missing or empty")
    else:
        try:
            final_atoms = ase_read(stdout_path, index=-1, format="espresso-out")
            n_atoms = len(final_atoms)
            calc = final_atoms.calc
            if calc is not None:
                results = calc.results
                if "energy" in results:
                    energy = float(results["energy"])
                elif "free_energy" in results:
                    energy = float(results["free_energy"])
                if "forces" in results:
                    forces = np.asarray(results["forces"], dtype=np.float64)
                if "stress" in results:
                    stress = np.asarray(results["stress"], dtype=np.float64)
        except Exception as exc:  # noqa: BLE001 — ASE raises many subclasses
            notes_list.append(f"espresso-out parse failed: {exc}")

        # Final convergence sanity check: pw.x prints "JOB DONE." on success. Search the whole
        # file: with many MPI ranks, each rank's "Fortran STOP"/IEEE-exception lines can push
        # "JOB DONE." out of any fixed-size tail.
        try:
            with open(stdout_path) as f:
                text = f.read()
            converged = (
                return_code == 0
                and energy is not None
                and forces is not None
                and "JOB DONE." in text
            )
            if "convergence NOT achieved" in text:
                converged = False
                notes_list.append("SCF did not converge")
        except OSError:
            pass
        magmoms = _parse_site_moments(stdout_path, n_atoms, notes_list)

    return DFTResult(
        backend=backend_name,
        work_dir=os.path.abspath(work_dir),
        return_code=return_code,
        converged=converged,
        energy_eV=energy,
        forces_eV_per_A=forces,
        stress_eV_per_A3=stress,
        n_atoms=n_atoms,
        wall_time_sec=elapsed_sec,
        final_atoms=final_atoms,
        magmoms_muB=magmoms,
        notes="; ".join(notes_list) if notes_list else None,
    )


def _parse_site_moments(stdout_path: str, n_atoms: int | None, notes: list[str]):
    """Collinear site moments of a pw.x run (zeros when spin-unpolarized); see DFTResult."""
    import numpy as np

    if n_atoms is None:
        return None
    with open(stdout_path, errors="replace") as f:
        text = f.read()
    mode = qe_spin_mode(text)
    if mode == "unpolarized":
        return np.zeros(n_atoms)
    if mode == "noncollinear":
        notes.append("non-collinear site moments are not parsed")
        return None
    try:
        moments = qe_collinear_site_moments(text, n_atoms)
    except ValueError as exc:
        notes.append(str(exc))
        return None
    if moments is None:
        notes.append("spin-polarized run printed no complete site-moment block")
        return None
    return np.asarray(moments, dtype=np.float64)


# --------------------------------------------------------------------------- #
# Template-based pw.in writer (mirror of vasp_io.write_incar template path)   #
# --------------------------------------------------------------------------- #


def _write_pw_from_template(
    template_path: str | Path,
    atoms,
    pseudo_dir: str,
    kpts: tuple[int, int, int],
    koffset: tuple[int, int, int],
    pseudopotentials: dict[str, str] | None,
    input_path: str,
    prefix: str,
    outdir: str,
    magnetic_config=None,
    pseudo_manifest: str | Path | None = None,
    functional: str = "PBE",
    cutoff_override_reason: str | None = None,
) -> str:
    """Render a pw.in by appending structure-cards to a namelist template.

    With ``magnetic_config`` the ``ntyp``, ``nspin`` and ``starting_magnetization`` entries,
    ``ATOMIC_SPECIES`` and ``ATOMIC_POSITIONS`` come from the magnetic type mapping; a template
    that already sets magnetic keys is rejected instead of silently overridden.

    The template file may contain any of these ``str.format`` placeholders:
    ``{nat}``, ``{ntyp}``, ``{pseudo_dir}``, ``{prefix}``, ``{outdir}``,
    ``{natoms}`` (alias of ``nat``).

    After substitution the function appends ``ATOMIC_SPECIES``,
    ``CELL_PARAMETERS angstrom``, ``ATOMIC_POSITIONS angstrom`` and
    ``K_POINTS automatic`` derived from ``atoms``, ``kpts`` and
    ``koffset``. Pseudopotential filenames are taken from
    ``pseudopotentials`` when given, else auto-detected by scanning
    ``pseudo_dir`` for the first file matching ``<symbol>.*UPF``
    (case-insensitive).
    """
    # Approximate atomic masses (g/mol). Reused from qe_relax to avoid
    # leaking that table into the public API of this module.
    from matsim_agents.backends.dft.qe_relax import _ATOMIC_MASS  # noqa: PLC2701

    template_path = Path(template_path)
    text = template_path.read_text()

    symbols_unique = sorted(set(atoms.get_chemical_symbols()))
    nat = len(atoms)
    ntyp = len(symbols_unique)

    # Auto-detect UPF filenames if the user did not pin them.
    if pseudopotentials is None:
        pseudopotentials = {}
        pdir = Path(pseudo_dir)
        for sym in symbols_unique:
            matches = sorted(
                p.name
                for p in pdir.iterdir()
                if p.is_file()
                and p.name.lower().endswith(".upf")
                and p.name.split(".")[0].lower() == sym.lower()
            )
            if not matches:
                raise FileNotFoundError(
                    f"No UPF pseudopotential found for {sym!r} in {pdir}. "
                    "Provide qe.pseudopotentials = {{Sym: filename}} explicitly."
                )
            pseudopotentials[sym] = matches[0]

    mtypes = None
    if magnetic_config is not None:
        from matsim_agents.backends.dft.qe_magnetic import (
            build_magnetic_types,
            inject_system_entries,
            reject_contradictory_text,
        )

        reject_contradictory_text(text, str(template_path))
        mtypes = build_magnetic_types(atoms, magnetic_config, pseudopotentials)
        ntyp = mtypes.ntyp
        text = re.sub(r"(?i)(?<![\w(])(ntyp\s*=\s*)\d+", rf"\g<1>{ntyp}", text)
        text = inject_system_entries(text, mtypes.system_entries(), str(template_path))

    fmt_kwargs = dict(
        nat=nat,
        natoms=nat,
        ntyp=ntyp,
        pseudo_dir=os.path.abspath(pseudo_dir),
        prefix=prefix,
        outdir=outdir,
    )
    try:
        text = text.format(**fmt_kwargs)
    except KeyError as exc:
        raise ValueError(
            f"pw_template {template_path} references unknown placeholder {{{exc.args[0]}}}. "
            f"Allowed: {sorted(fmt_kwargs)}."
        ) from exc

    from ase.io.espresso import read_fortran_namelist

    from matsim_agents.backends.dft.pseudo_validation import (
        load_manifest,
        require_valid_pseudopotentials,
    )

    namelists, _ = read_fortran_namelist(io.StringIO(text))
    system = namelists.get("system", {})
    control = namelists.get("control", {})
    for key in ("ecutwfc", "ecutrho"):
        value = system.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"pw_template must specify a positive finite {key}")
    rendered_dir = control.get("pseudo_dir")
    if rendered_dir is None or Path(str(rendered_dir)).resolve() != Path(pseudo_dir).resolve():
        raise ValueError(
            "pw_template pseudo_dir must match the configured pseudopotential directory"
        )
    require_valid_pseudopotentials(
        {sym: pseudopotentials[sym] for sym in symbols_unique},
        pseudo_dir,
        ecutwfc_ry=float(system["ecutwfc"]),
        ecutrho_ry=float(system["ecutrho"]),
        manifest=load_manifest(pseudo_manifest) if pseudo_manifest else None,
        functional=str(system.get("input_dft", functional)),
        override_reason=cutoff_override_reason,
    )

    cards: list[str] = [text.rstrip(), ""]
    cards.append("ATOMIC_SPECIES")
    if mtypes is not None:
        cards.extend(mtypes.species_lines())
    else:
        for sym in symbols_unique:
            mass = _ATOMIC_MASS.get(sym, 1.0)
            cards.append(f"  {sym}  {mass:.4f}  {pseudopotentials[sym]}")
    cards.append("")
    cards.append("CELL_PARAMETERS angstrom")
    for v in atoms.cell.array:
        cards.append(f"  {v[0]:18.10f} {v[1]:18.10f} {v[2]:18.10f}")
    cards.append("")
    cards.append("ATOMIC_POSITIONS angstrom")
    if mtypes is not None:
        cards.extend(mtypes.position_lines(atoms))
    else:
        for sym, pos in zip(atoms.get_chemical_symbols(), atoms.get_positions(), strict=True):
            cards.append(f"  {sym}  {pos[0]:18.10f} {pos[1]:18.10f} {pos[2]:18.10f}")
    cards.append("")
    cards.append("K_POINTS automatic")
    cards.append(f"  {kpts[0]} {kpts[1]} {kpts[2]}  {koffset[0]} {koffset[1]} {koffset[2]}")
    cards.append("")

    Path(input_path).parent.mkdir(parents=True, exist_ok=True)
    Path(input_path).write_text("\n".join(cards))
    return os.path.abspath(input_path)
