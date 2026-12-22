# MLIP qualification gate and validation tools

Status: software implemented and unit-tested on synthetic inputs. None of it has been run on a
real HydraGNN checkpoint or with QE; every threshold below is a proposed default.

## Gate (required before any MLIP stage)

The physics limits against PBE (a, B, Cij, phonons, QHA alpha, stress/energy consistency, Cr
handling) are those of `mlip_qualification_gate.py` and `benchmarks/refractory_physics/gate.yaml`.
`scripts/diagnostics/mlip_qualify.py run` applies that gate, adds per-element extensivity and
held-out energy/force errors (`gate_thresholds.yaml`, `hydragnn_extensivity_gate.py
--test-split`), and writes a record (`qualification.json`) holding every check and the SHA-256 of
the model files plus identifier. `mlip_qualify.py verify` (or `gate.verify_record`) exits 1 unless
the record passed for exactly that model; a missing reference, element or report is a failure.
Every report records the `model_sha256` it evaluated, and `run` refuses one made for another model
or other settings: pass the same `--mlip-config` to each evaluation. A
model whose checkpoint is chosen at load time cannot be recorded.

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

Finite temperature in the evaluation is quasi-harmonic (no anharmonic or electronic free energy); MD
thermal expansion (md_thermal_expansion.py) is the check on it. The neutron spectrum is illustrative.

## Finite temperature: MD vs QHA

`scripts/diagnostics/md_thermal_expansion.py` runs zero-pressure Berendsen NPT at several
temperatures and fits `alpha_L = d ln a / dT`, to compare with the QHA `alpha_L` of
`mlip_physics_eval.py`. Classical MD has no zero-point motion, so compare only above about the
Debye temperature (W: ~400 K), and use the QHA value of the same range. Unit-tested on EMT only;
the 0.3 relative tolerance is a proposed default. Anharmonic and electronic free-energy terms are
still absent from the QHA itself; the MD number shows how much they matter for the model, not
what they are in DFT.
