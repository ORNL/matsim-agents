# Run artifacts, provenance, and restarts

Scientific workflows write collision-resistant run directories rather than
placing mutable outputs directly in a shared working directory.

```text
runs/<UTC-timestamp>_<random-suffix>/
├── request.json
├── resolved_config.json
├── provenance.json
├── events.jsonl
├── result.json
├── structures/
├── calculations/
├── datasets/
└── models/
```

The timestamp makes runs readable to humans; the random suffix prevents two
concurrent jobs started in the same second from colliding.

## Authoritative records

- `request.json` stores what the caller requested.
- `resolved_config.json` stores defaults and environment substitutions after
  validation. It is the configuration that was actually executed.
- `provenance.json` records workflow and backend identity, software/model
  versions, checkpoint hashes, random seed, units, numerical settings, energy
  reference, and parent run or dataset identifiers.
- `events.jsonl` is an append-only state transition and decision stream.
- `result.json` contains status, evidence, convergence, validations, metrics,
  artifacts, and a failure reason when applicable.

Named subdirectories contain the immutable scientific artifacts referenced by
these records. User-facing analysis should follow recorded artifact paths
rather than guessing filenames.

## Restart contract

Active-learning runs may resume from completed iteration state. Restart logic
must:

1. recognize completed labels and never append them twice;
2. preserve the original backend and energy reference;
3. reuse validated artifacts rather than rerunning them silently;
4. create an explicit event when work is retried or skipped;
5. retain failed calculations and their reasons;
6. never promote a newly trained model without the configured approval.

Done work is recorded with `core.restart.KeyedResultLog`, an append-only JSONL of `{key, result}` entries. The key
holds every input and method setting that would change the result, so a changed configuration misses and reruns.
Active-learning DFT labelling is its only user so far (`workflows/active_learning/labelling.py`). State and result
files are written with `core.fileio.atomic_write_text` and log lines with `core.fileio.append_line`, so an interrupted
run never leaves a half-written file.

A configuration or dataset change should create a new run or a new versioned
artifact with parent lineage. It must not rewrite the provenance of an older
result.

### QE warm start from a converged neighbour

With `dft.qe.warm_start.enabled: true`, a `pw.x` single point starts from the converged state of a
nearby structure instead of atomic+random wavefunctions (`backends/dft/qe_warm_start.py`). A donor
qualifies only when its input equals the new one apart from the atomic coordinates and run control
(same cell, species labels per site, magnetization, k-points, cutoffs, thresholds), it converged, it
ran with the same MPI ranks and k-point pools, and its atoms are within `max_rms_displacement_A`
(default 0.5 Å). Donors are looked up in the job's attempt archive and in `search_dirs`.

The nearest donor's `pwscf.save` is moved, not copied, into the new run, so each donor serves one
run; `warm_start.json` in the new run and `warm_start_donated.json` in the donor record the link.
The donor's `pw.in` and `pw.out`, and therefore its label, are kept. No donor, or a warm launch that
fails, means a cold start. A 54-atom W-alloy DLM frame on Lux gave the same total energy to all
printed digits and forces within 2e-5 Ry/bohr, in 48 instead of 66 SCF iterations (20% less wall
time).

## Dataset governance

Before labeled structures enter a training dataset, validation checks finite
energies and forces, force dimensions, geometry identity, backend identity,
and duplicate hashes. The manifest records the accepted and rejected counts
and a SHA-256 digest. Files loaded through pickle-based scientific formats must
be treated as trusted inputs because Python pickle deserialization can execute
code.

## Comparing runs

Cross-machine comparisons first require the same Git commit, input structure
digest, scientific configuration, model identity, and energy reference. Only
then should energies, forces, positions, convergence, throughput, and scaling
be compared. Floating-point portability uses documented tolerances rather than
bitwise equality. See the
[portability benchmark](../benchmarks/portability/README.md).

