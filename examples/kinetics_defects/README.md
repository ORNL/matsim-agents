# Kinetics and defect catalog (exploratory)

1. `matsim-agents defects catalog plan catalog.yaml`, then `generate catalog.yaml --out catalog_out [--relax]`
2. `matsim-agents neb mlip neb.yaml` (dry), then `--dispatch --out neb_run` (GPU)
3. `matsim-agents kinetics build-network build.yaml --out network.json`
4. `matsim-agents kinetics validate network.json --initial-state <label>`
5. `matsim-agents kinetics kmc kmc.yaml --out kmc_out`

All outputs are exploratory MLIP results; see docs/workflows/kinetics-and-defect-catalog.md.
