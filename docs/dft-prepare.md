# Preparing QE calculations from a launcher: `dft prepare`

An external launcher or orchestrator (for example a Slurm wrapper that owns the allocation) can
ask matsim-agents to write the Quantum ESPRESSO inputs of a campaign through a stable command and
read back a JSON manifest, instead of importing engine functions or walking the output directory.
Nothing is submitted and no `pw.x` runs.

## Commands

```bash
# Full-supercell campaign: SCF cells (one per structure and magnetic state) and NEB endpoint records
matsim-agents dft prepare campaign \
    --workflow-config examples/fusion_bcc_1024/campaign.yaml \
    --output-dir /path/to/campaign-inputs \
    --scf-profile hard-metal-conservative

# K-point convergence scan on the 128-atom test cell (k4 / k6 / k8 meshes)
matsim-agents dft prepare kconv --application examples/fusion_bcc_1024/application.yaml \
    --output-dir /path/to/kconv
```

| Option | Meaning |
| --- | --- |
| `--application FILE` | An application YAML; its `workflow_config` is the campaign file. Its workflow must be `full_supercell_campaign`. |
| `--workflow-config FILE` | The campaign YAML directly. Give exactly one of the two. |
| `--output-dir DIR` | Where the calculations are written (created if missing). |
| `--scf-profile NAME` | A named SCF-solver profile. |
| `--git-revision REV` | `campaign` only: revision recorded in `campaign_manifest.json` (default: the engine checkout's `HEAD`). |
| `--strict` | Exit 1 when a calculation is `INPUT_BLOCKED` (for example, missing pseudopotentials). |

The generated `pw.in` files, `campaign_manifest.json` (campaign) and `manifest.json` (scan) are
byte-identical to what `prepare_campaign` and `scripts/qe_kpoint_convergence.py prepare` write
for the same configuration; those code paths are unchanged and still work. The verb adds
`prepared_manifest.json` and the per-calculation `workload.json`.

## The manifest

The same JSON is printed on stdout and written to `OUTPUT_DIR/prepared_manifest.json`.

| Field | Content |
| --- | --- |
| `schema_version` | `1` |
| `verb` | `prepare campaign` or `prepare kconv` |
| `engine_version`, `engine_commit` | the engine that wrote the inputs |
| `campaign_id`, `scf_profile` | as configured |
| `config` | `path` and `sha256` of the configuration file read |
| `output_dir` | absolute path of the output directory |
| `calculations[]` | per calculation: `calc_id`, `kind`, `calc_dir`, `pw_in`, `pw_in_sha256`, `workload_json`, `status`, `atoms` |

`kind` is `scf` (a campaign cell), `k-convergence` (a scan mesh; also `mesh` and
`equivalent_full_cell_mesh`) or `neb` (an endpoint record: no `pw.in`, because NEB needs relaxed
endpoints first). `calc_dir`, `pw_in` and `workload_json` are relative to `output_dir`, so the
manifest stays valid when the directory is moved or archived; `pw_in` and `workload_json` are
`null` when no input was written (`status` then says why, for example `INPUT_BLOCKED: missing
pseudopotentials W,Ta` or `COMPETITION_SKIPPED`). `config.path` and `output_dir` record where the
run happened and are not reused as input paths.

## Python API

```python
from matsim_agents.workflows.campaign_prepare import prepare_campaign_calculations

manifest = prepare_campaign_calculations("campaign.yaml", "inputs", scf_profile="default")
```
