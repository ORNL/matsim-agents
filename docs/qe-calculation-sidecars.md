# QE calculation sidecars and resource limits

This page describes the machine-readable files and environment variables that let an external
launcher, scheduler or monitoring tool work with prepared Quantum ESPRESSO calculations without
parsing `pw.in` or changing generated inputs. All of it is additive: generated `pw.in` files and
the existing manifests are byte-identical with or without these features, and every default is
unchanged when the environment variables are unset.

## Timing-probe allow-list

A timing probe is a short copy of a prepared `pw.in` that a launcher runs to measure speed and
memory (for example three SCF iterations on one node) before it commits a large allocation. A
probe is never a result. The engine publishes the keys a probe may change:

```python
from matsim_agents.backends.dft.qe_probe import PROBE_ALLOWED_KEYS, check_probe_keys

print(PROBE_ALLOWED_KEYS)  # ('electron_maxstep', 'outdir', 'disk_io')
check_probe_keys(["electron_maxstep"])  # passes; any other key raises ValueError
```

| Key | Namelist | Why a probe may change it |
| --- | --- | --- |
| `electron_maxstep` | `&ELECTRONS` | stop after a few SCF iterations |
| `outdir` | `&CONTROL` | write scratch data outside the calculation directory |
| `disk_io` | `&CONTROL` | reduce wavefunction and charge-density output |

Cutoffs, k-points, smearing, functional, species, magnetism, Hubbard terms, SCF mixing and
convergence thresholds are not on the list. The writer default `electron_maxstep = 200` is
unchanged; a probe lowers it in its own copy only.

## Per-calculation sidecars

Each prepared or run calculation directory can hold two JSON files next to `pw.in` and `pw.out`,
one pair per directory. Both carry `schema_version` (currently `1`); they are validated by the
pydantic models in `matsim_agents.backends.dft.qe_sidecars`. They are new files: `pw.in`, `pw.out`
and the campaign manifests are never changed, and no manifest key is added.

### `workload.json`: what is to be run

Written when the input is prepared (`prepare_campaign`, the gas-supercell campaign,
`scripts/qe_kpoint_convergence.py prepare`) and again whenever `QEBackend` renders `pw.in`. Every
field is a copy of what the input already says.

| Group | Fields |
| --- | --- |
| identity | `schema_version`, `engine_version`, `engine_commit`, `calc_id`, `code`, `input.path`, `input.sha256` |
| `system` | `n_atoms`, `species` (atoms per element), `n_electrons` (from the UPF `z_valence` values; `null` if a UPF is unreadable), `nspin`, `noncollinear`, `magnetic`, `hubbard`, `volume_A3` |
| `numerics` | `calculation`, `ecutwfc_ry`, `ecutrho_ry`, `occupations`, `smearing`, `degauss_ry`, `conv_thr_ry`, `electron_maxstep`, `kmesh`, `kmesh_shift`, `n_kpoints_mesh` (full mesh), `n_kpoints` (irreducible; `null` before pw.x runs, see `outcome.json`), `forces`, `stress` |
| `pseudopotentials` | per species label: `file`, `element`, `sha256`, `z_valence`, `paw` |
| `intended` | `nodes`, `ranks_per_node`, `total_ranks`, `threads_per_rank`, `npool`; each is `null` unless known. A launch given to the backend supplies nodes, ranks and threads; the pool count comes from `MATSIM_DFT_NPOOL` or `QE_NPOOL`, and threads from `OMP_NUM_THREADS` when there is no launch. |
| `probe_allowed_keys` | the timing-probe allow-list above |
| `overrides` | optional: the overlay overrides applied when the input was prepared by `matsim-agents dft prepare` (see [dft-prepare.md](dft-prepare.md)); `null` otherwise |

### `outcome.json`: how a run ended

Written by `QEBackend.run_one` after the run, and on demand for a calculation that a scheduler ran:

```bash
matsim-agents dft write-outcome CALC_DIR [--return-code N] [--wall-time-sec S] [--node-hours H]
matsim-agents dft write-workload CALC_DIR
```

`write-outcome` exits 0 whenever it wrote the file, converged or not; read the file. The fields
come from `pw.out` through the existing parsers (`parse_pw_stdout`, `parse_observables`):

| Field | Meaning |
| --- | --- |
| `output_present` | `pw.out` exists and is not empty; otherwise the record is unconverged and `error_text` says so |
| `job_done` | pw.x printed `JOB DONE.` |
| `scf_converged` | `convergence has been achieved` and no `convergence NOT achieved` |
| `converged` | `job_done`, `scf_converged`, an energy was printed, and for `relax`/`vc-relax` the BFGS optimization converged |
| `n_iterations`, `scf_iterations_total` | iterations of the last SCF cycle, and over all cycles |
| `total_energy_ry`, `total_energy_eV` | last `!` total energy |
| `estimated_scf_accuracy_ry`, `fermi_energy_eV` | last printed values; `null` when pw.x printed none |
| `n_kpoints`, `npool`, `mpi_processes` | the irreducible k-point count and layout pw.x reports |
| `wall_time_sec` | pw.x's `PWSCF ... WALL`, else the caller's value (a killed run prints none) |
| `has_forces`, `has_stress` | forces / stress were printed |
| `return_code`, `error_text` | launcher exit code if given; the `Error in routine ...` message if pw.x wrote one |
| `node_hours_consumed`, `node_hours_source` | node-hours if the caller knows them; the source is recorded with the value |

A sidecar that cannot be written (for example a read-only directory) is logged and never fails the
calculation.

## Resource limits passed through the environment

An external launcher or scheduler that owns the allocation can set two limits without editing any
configuration. Both are read when a QE run is launched (`QEBackend`, and `run_pw` for relaxations).
Unset or empty means the variable is ignored and behaviour is unchanged; a value that is not a
positive integer raises `ValueError` naming the variable, so a requested limit is never dropped
silently. Generated `pw.in` files do not depend on either variable.

| Variable | Effect when set |
| --- | --- |
| `MATSIM_DFT_NPOOL` | exports `QE_NPOOL=<value>` to the launch environment; the step launchers (for example `deployments/lux/launchers/_qe-step-lux.sh`) turn it into `pw.x -nk`. It replaces an inherited `QE_NPOOL`. A launcher that does not read `QE_NPOOL` is unaffected. |
| `MATSIM_DFT_TIMEOUT_SEC` | timeout of one `pw.x` launch in seconds; replaces the configured `dft.qe.timeout_sec` (default 7200). Checkpointing (`dft.qe.checkpoint`) uses the same value. |

The pool count in effect is also recorded in `workload.json` (`intended.npool`) and, as pw.x
reports it, in `outcome.json` (`npool`).

## Node-hour cap

`MATSIM_MAX_NODE_HOURS` lets an external launcher bound the node-hours a run may spend. It is a
hard stop: the budget ledger refuses to reserve (or retry) beyond it, counting reserved, committed
and consumed node-hours together, and the multi-formula campaign stops when its used node-hours
reach it. The campaign's own `budget.max_node_hours` or ledger total still applies; the stricter of
the two wins, so a campaign can lower the cap but never raise it. Unset or empty: no external cap
and nothing changes. A value that is not a positive finite number raises `ValueError`.

```python
from matsim_agents.core.node_hour_cap import external_node_hour_cap
from matsim_agents.execution.budget import BudgetLedger

ledger = BudgetLedger(total_node_hours=100.0)
ledger.apply_external_cap(external_node_hour_cap())  # optional: the ledger also reads the variable
```

The cap is read at use and never written into saved state: `ledger.json`, campaign state and
manifests are unchanged by it. `outcome.json` records the cap in force (`node_hour_cap`) and the
consumption: `matsim-agents dft write-outcome CALC_DIR --ledger LEDGER.json` reports the
`actual_node_hours` the ledger recorded for the calculation's latest attempt (`node_hours_source`
is `ledger`), `--node-hours` states a figure directly (`caller`), and neither is reported while the
attempt is not yet consumed.
