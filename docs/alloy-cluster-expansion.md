# Alloy cluster expansion and Monte Carlo

Status: exploratory. No result of this module is qualified or validated.

`PairModel` (`science/alloy_thermo/hamiltonians.py`) is a two-shell pair model and is
unchanged. `science/alloy_thermo/cluster_expansion.py` adds a general multicomponent expansion
with point, pair, triplet and optional quadruplet clusters on a BCC supercell.

## Basis

Orthonormal Sanchez-Ducastelle-Gratias point functions (`K - 1` per site, Gram-Schmidt of
`1, x, x^2, ...` under the uniform species measure; for a binary this is `+-1`). The energy is
`E = N J0 + sum J[o,d] S[o,d]` where `S` sums the product of point functions over all clusters
of orbit `o` and all distinct assignments `d` of function indices to the cluster's sites. ECIs
are in eV per cluster term (binary pair ECI = coefficient of `sigma_i sigma_j` per bond).
Orbits are labelled by the sorted shell indices of the cluster's legs; they are not derived from
the space group, so congruent but lattice-inequivalent clusters would be merged (not seen for
the small BCC clusters supported). The supercell must have every perpendicular width at least
twice the largest shell cutoff (4 pair shells need a `4x4x4` cubic cell).

## Fit

`fit_cluster_expansion` does ridge or lasso (numpy only; coordinate descent for lasso), with the
constant unpenalised and alpha chosen by k-fold cross-validation. `cv_rmse_meV_atom` is the
out-of-fold RMSE at the chosen alpha. It is slightly optimistic because alpha was selected on the
same folds, and it measures interpolation within the training distribution (random
configurations at the planned compositions). A rank deficit (for example a single composition)
is reported in `problems`.

## Monte Carlo

`ClusterExpansionHamiltonian` implements the `LatticeHamiltonian` protocol, so it plugs into
`run_monte_carlo` (canonical swaps or semi-grand flips, temperature ladder, Warren-Cowley SRO,
heat capacity). Energy changes touch only clusters containing the moved sites, using per-orbit
lookup tables.

## Workflow and CLI

`matsim-agents alloy-ce run CONFIG --out DIR [--dry-run]`; schema in
`workflows/alloy_cluster_expansion.py` (`ClusterExpansionConfig`), example in
`examples/alloy_cluster_expansion/fecr_bcc.yaml`. The plan (`plan.json`) is always written
first and no reference calculation happens in `--dry-run`. Energies come from `training.mlip`
(static energies through `make_mlip_calculator`) or a precomputed `training.energies_file`.

## Limitations

* Ideal-lattice occupations; relaxation enters only via reference energies.
* Random training configurations sample ordered states poorly; compare MC end states with the
  reference calculator, and add training data from ordered or MC-sampled structures.
* Finite periodic cell: order-disorder temperatures are rounded and shifted; no vibrational or
  magnetic entropy.
* Tests use analytic Hamiltonians only; no MLIP-derived expansion has been fit or checked here.
