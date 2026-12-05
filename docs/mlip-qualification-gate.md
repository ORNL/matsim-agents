# MLIP qualification gate and validation tools

Status: software implemented and unit-tested on synthetic inputs. None of it has been run on a
real HydraGNN checkpoint or with QE; every threshold below is a proposed default.

## Gate (required before any MLIP stage)

`scripts/diagnostics/mlip_qualify.py run` reads the reports of `mlip_physics_eval.py`
(`--reference benchmarks/refractory_physics/pbe.yaml`, all six elements) and
`hydragnn_extensivity_gate.py` (one per element, with `--test-split`) and checks, against
`benchmarks/refractory_physics/gate_thresholds.yaml`: lattice constant, `B`, `C_ij`, absence of
imaginary phonons, agreement of `B` from stress and from `E(V)`, extensivity and the held-out
energy and force errors. A missing reference, element or report is a failure. The record
(`qualification.json`) lists every check and the SHA-256 of the model files plus identifier;
`mlip_qualify.py verify` (or `gate.verify_record`) exits 1 unless the record passed for exactly
that model. A model whose checkpoint is chosen at load time cannot be recorded.
Cr `B` and `C_ij` are informational: `pbe.yaml` has antiferromagnetic references.

## DFT validation sets (not training data)

`scripts/datasets/validation_sets.py build` writes mixing (B2 W-X, random cells at the target
composition), defect (vacancy, divacancy, dumbbells, solutes, solute-vacancy, vacancy-jump
positions) and collision (1.2-2.4 A, <111>/<100>) cells in the format of
`near_equilibrium_qe.py`, so `label` and `collect` run them with the same protocol; `compare`
reports the MLIP error of excess energies (offsets cancel) and forces. Defect and jump cells are
single points; DFT NEB for reference barriers (e.g. W vacancy migration) is a separate, still
open step.

## One DFT protocol

`scripts/datasets/qe_protocol_check.py`: `cutoff-*` compares stress and `C_ij` of 2-atom cells
at two cutoffs (80/960 vs 100/1200 Ry); `magnetism-*` measures the AFM-NM energy difference of
Cr. The labelling protocol is fixed after these two results, not before.

## Cascades

`scripts/cascade/threshold_displacement.py` computes `E_d` per direction with the same
calculator the cascade stage builds (model + additive ZBL, justification required) and compares
with a reference value. `--short-range none` shows what the model does alone.

## Out-of-distribution flag

`scripts/diagnostics/mlip_committee.py`: spread of several model variants on a trajectory;
frames above the energy/force tolerances are flagged (exit 1). Take the tolerances from the
spread on held-out frames.

## Known limits (not addressed here)

Finite temperature is quasi-harmonic only (no anharmonic or electronic free energy); an MD
thermal-expansion check against QHA has not been written. The neutron spectrum is illustrative.
