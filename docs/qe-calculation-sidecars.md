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
