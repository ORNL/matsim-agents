## Summary
- `defects catalog plan|generate`: defect catalog (vacancy clusters, voids, SIA dumbbells/sites/clusters, loops, Frenkel pairs, solute and He/H complexes, transmutation) with manifest and optional HydraGNN branch-7 relaxation, formation and binding energies.
- `neb mlip`: dry-run-by-default MLIP climbing-image NEB over catalog entries or prepared structures; seven new mechanisms registered.
- `kinetics build-network|validate|kmc`: NEB records to a serialized TransitionNetwork and exploratory ensemble KMC with an Arrhenius first-passage summary; qualified KMC is refused without qualified evidence.
- Network JSON round-trip, docs, example configs.

All results are exploratory: no result is qualified, `magnetic_verdict` is `not_assessed`.

## Test plan
- [x] `pytest tests/test_defect_catalog.py tests/test_neb_mlip.py tests/test_kinetics_cli.py tests/test_kinetics_serialization.py tests/test_package_boundaries.py` (EMT stand-in, no GPU)
- [ ] Real HydraGNN run on GPU (not done)

🤖 Generated with [Claude Code](https://claude.com/claude-code)
