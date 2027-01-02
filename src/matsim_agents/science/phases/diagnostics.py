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

"""Three independent phase diagnostics and a classifier that reports disagreement.

* ``metric``: cell lengths per parent repeat (axial ratio) and the largest cell-angle deviation.
* ``local``: cation coordination by anions within a cutoff (with a cutoff-sensitivity check) and
  the per-axis RMS anion displacement from the parent sites (ordered anion shifts along one axis
  are the tetragonal signature a near-cubic metric can hide).
* ``diffraction``: a broadened powder pattern compared by cosine similarity.

No universal cutoffs: each diagnostic is assigned to the nearest *reference signature* computed
with the same model and protocol from known phases. A diagnostic whose nearest and second-nearest
references are within ``ambiguity_margin`` of each other is ambiguous; diagnostics that disagree,
or any ambiguous one, make the frame ``unresolved``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
from pydantic import BaseModel, ConfigDict, Field

UNRESOLVED = "unresolved"


class DiagnosticSettings(BaseModel):
    model_config = ConfigDict(frozen=True)

    cation_species: tuple[str, ...] = Field(min_length=1)
    anion_species: tuple[str, ...] = Field(min_length=1)
    coordination_cutoff_A: float = Field(gt=0)
    cutoff_sensitivity_A: float = Field(default=0.1, ge=0)
    repeats: tuple[int, int, int] = (1, 1, 1)
    two_theta_range: tuple[float, float] = (20.0, 80.0)
    two_theta_step: float = Field(default=0.05, gt=0)
    peak_width_deg: float = Field(default=0.3, gt=0)
    wavelength: str = "CuKa"
    ambiguity_margin: float = Field(default=0.5, ge=0)


class PhaseSignature(BaseModel):
    """Diagnostics of one structure (or the mean over a window of frames)."""

    model_config = ConfigDict(frozen=True)

    axial_ratio: float
    max_angle_deviation_deg: float
    mean_coordination: float
    coordination_shift_on_cutoff: float
    displacement_rms_A: tuple[float, float, float] | None = None
    displacement_anisotropy: float | None = None
    pattern: tuple[float, ...] = ()


def axial_ratio(atoms: Atoms, repeats: Sequence[int]) -> tuple[float, float]:
    """(largest / smallest per-repeat cell length, largest |angle - 90| in degrees)."""
    lengths = atoms.cell.lengths() / np.asarray(repeats, float)
    angles = atoms.cell.angles()
    return float(lengths.max() / lengths.min()), float(np.abs(angles - 90.0).max())


def _coordination(atoms: Atoms, settings: DiagnosticSettings, cutoff: float) -> float:
    symbols = np.array(atoms.get_chemical_symbols())
    i, j = neighbor_list("ij", atoms, cutoff)
    cation = np.isin(symbols, settings.cation_species)
    anion = np.isin(symbols, settings.anion_species)
    keep = cation[i] & anion[j]
    counts = np.bincount(i[keep], minlength=len(atoms))[cation]
    return float(counts.mean()) if counts.size else 0.0


def anion_displacements(
    atoms: Atoms, reference_positions_A: np.ndarray, settings: DiagnosticSettings
) -> np.ndarray:
    """Minimum-image displacement ``(n_anion, 3)`` of each anion from its parent site, in the
    current cell's Cartesian frame. Atom order must match the reference."""
    ref = np.asarray(reference_positions_A, float)
    if ref.shape != (len(atoms), 3):
        raise ValueError("reference positions must match the atoms one to one")
    anion = np.isin(atoms.get_chemical_symbols(), settings.anion_species)
    inv = np.linalg.inv(atoms.cell.array)
    frac = (atoms.positions[anion] - ref[anion]) @ inv
    frac -= np.rint(frac)
    disp = frac @ atoms.cell.array
    return disp - disp.mean(axis=0)


def diffraction_pattern(atoms: Atoms, settings: DiagnosticSettings) -> np.ndarray:
    """Unit-normalized, Gaussian-broadened powder pattern on the settings' 2-theta grid."""
    from pymatgen.analysis.diffraction.xrd import XRDCalculator
    from pymatgen.io.ase import AseAtomsAdaptor

    structure = AseAtomsAdaptor.get_structure(atoms)
    lo, hi = settings.two_theta_range
    peaks = XRDCalculator(wavelength=settings.wavelength).get_pattern(
        structure, scaled=False, two_theta_range=(lo, hi)
    )
    grid = np.arange(lo, hi + settings.two_theta_step / 2, settings.two_theta_step)
    sigma = settings.peak_width_deg / 2.3548
    x, y = np.asarray(peaks.x), np.asarray(peaks.y)
    pattern = (y[None, :] * np.exp(-0.5 * ((grid[:, None] - x[None, :]) / sigma) ** 2)).sum(1)
    norm = np.linalg.norm(pattern)
    return pattern / norm if norm > 0 else pattern


def signature(
    atoms: Atoms,
    settings: DiagnosticSettings,
    *,
    reference_positions_A: np.ndarray | None = None,
    with_pattern: bool = True,
) -> PhaseSignature:
    ratio, angle = axial_ratio(atoms, settings.repeats)
    c0 = _coordination(atoms, settings, settings.coordination_cutoff_A)
    shifts = [
        abs(_coordination(atoms, settings, settings.coordination_cutoff_A + s) - c0)
        for s in (-settings.cutoff_sensitivity_A, settings.cutoff_sensitivity_A)
    ]
    rms = anis = None
    if reference_positions_A is not None:
        disp = anion_displacements(atoms, reference_positions_A, settings)
        r = np.sqrt((disp**2).mean(axis=0))
        rms = (float(r[0]), float(r[1]), float(r[2]))
        # Axial minus mean basal RMS shift (A): finite for an undistorted reference.
        anis = float(np.sort(r)[2] - np.sort(r)[:2].mean())
    return PhaseSignature(
        axial_ratio=ratio,
        max_angle_deviation_deg=angle,
        mean_coordination=c0,
        coordination_shift_on_cutoff=float(max(shifts)),
        displacement_rms_A=rms,
        displacement_anisotropy=anis,
        pattern=tuple(diffraction_pattern(atoms, settings)) if with_pattern else (),
    )


def mean_signature(signatures: Sequence[PhaseSignature]) -> PhaseSignature:
    """Window average; a transient frame does not decide the phase."""
    if not signatures:
        raise ValueError("no signatures to average")
    rms = [s.displacement_rms_A for s in signatures]
    anis = [s.displacement_anisotropy for s in signatures]
    patterns = [s.pattern for s in signatures if s.pattern]
    mean_pattern: tuple[float, ...] = ()
    if patterns:
        p = np.mean(np.asarray(patterns), axis=0)
        n = np.linalg.norm(p)
        mean_pattern = tuple(p / n if n > 0 else p)
    return PhaseSignature(
        axial_ratio=float(np.mean([s.axial_ratio for s in signatures])),
        max_angle_deviation_deg=float(np.mean([s.max_angle_deviation_deg for s in signatures])),
        mean_coordination=float(np.mean([s.mean_coordination for s in signatures])),
        coordination_shift_on_cutoff=float(
            np.max([s.coordination_shift_on_cutoff for s in signatures])
        ),
        displacement_rms_A=None
        if any(r is None for r in rms)
        else tuple(float(x) for x in np.mean(np.asarray(rms), axis=0)),
        displacement_anisotropy=None if any(a is None for a in anis) else float(np.mean(anis)),
        pattern=mean_pattern,
    )


class DiagnosticVote(BaseModel):
    diagnostic: str
    phase: str
    distances: dict[str, float]
    ambiguous: bool


class PhaseAssignment(BaseModel):
    phase: str
    votes: list[DiagnosticVote]
    reasons: list[str] = Field(default_factory=list)


def _features(sig: PhaseSignature, diagnostic: str) -> np.ndarray | None:
    if diagnostic == "metric":
        return np.array([sig.axial_ratio, sig.max_angle_deviation_deg])
    if diagnostic == "local":
        if sig.displacement_anisotropy is None:
            return np.array([sig.mean_coordination])
        return np.array([sig.mean_coordination, sig.displacement_anisotropy])
    return None


def _vote(
    diagnostic: str,
    sig: PhaseSignature,
    references: Mapping[str, Sequence[PhaseSignature]],
    margin: float,
) -> DiagnosticVote | None:
    distances: dict[str, float] = {}
    if diagnostic == "diffraction":
        if not sig.pattern:
            return None
        p = np.asarray(sig.pattern)
        for phase, refs in references.items():
            sims = [float(p @ np.asarray(r.pattern)) for r in refs if len(r.pattern) == len(p)]
            if sims:
                # 1 - cosine similarity, scaled by the spread between reference phases below.
                distances[phase] = 1.0 - max(sims)
        if len(distances) < 2:
            return None
        spread = max(distances.values()) - min(distances.values())
        ordered = sorted(distances.values())
        ambiguous = spread == 0 or (ordered[1] - ordered[0]) / spread < margin / 2
    else:
        x = _features(sig, diagnostic)
        pooled = [
            f
            for refs in references.values()
            for r in refs
            if (f := _features(r, diagnostic)) is not None and len(f) == len(x)
        ]
        if len(pooled) < 2:
            return None
        scale = np.std(np.asarray(pooled), axis=0)
        scale[scale == 0] = 1.0
        for phase, refs in references.items():
            feats = [
                f for r in refs if (f := _features(r, diagnostic)) is not None and len(f) == len(x)
            ]
            if feats:
                distances[phase] = float(np.linalg.norm((x - np.mean(feats, axis=0)) / scale))
        if len(distances) < 2:
            return None
        ordered = sorted(distances.values())
        ambiguous = ordered[1] - ordered[0] < margin
    best = min(distances, key=distances.__getitem__)
    return DiagnosticVote(
        diagnostic=diagnostic,
        phase=best,
        distances={k: round(v, 6) for k, v in distances.items()},
        ambiguous=bool(ambiguous),
    )


def classify(
    sig: PhaseSignature,
    references: Mapping[str, Sequence[PhaseSignature]],
    settings: DiagnosticSettings,
) -> PhaseAssignment:
    """Nearest reference phase per diagnostic; ``unresolved`` unless all agree unambiguously."""
    if len(references) < 2:
        raise ValueError("classification needs reference signatures for at least two phases")
    votes = [
        v
        for d in ("metric", "local", "diffraction")
        if (v := _vote(d, sig, references, settings.ambiguity_margin)) is not None
    ]
    reasons = []
    if sig.coordination_shift_on_cutoff > 0.5:
        reasons.append(
            f"mean coordination moves by {sig.coordination_shift_on_cutoff:.2f} when the cutoff "
            f"changes by {settings.cutoff_sensitivity_A} A: the cutoff sits inside a shell"
        )
    if len(votes) < 2:
        reasons.append("fewer than two diagnostics available")
    reasons += [f"{v.diagnostic} is ambiguous" for v in votes if v.ambiguous]
    phases = {v.phase for v in votes}
    if len(phases) > 1:
        reasons.append(
            "diagnostics disagree: " + ", ".join(f"{v.diagnostic}={v.phase}" for v in votes)
        )
    phase = votes[0].phase if votes and not reasons else UNRESOLVED
    return PhaseAssignment(phase=phase, votes=votes, reasons=reasons)


__all__ = [
    "UNRESOLVED",
    "DiagnosticSettings",
    "PhaseAssignment",
    "PhaseSignature",
    "anion_displacements",
    "axial_ratio",
    "classify",
    "diffraction_pattern",
    "mean_signature",
    "signature",
]
