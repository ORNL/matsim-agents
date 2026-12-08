# Preparing QE calculations from a launcher: `dft prepare` and the overlay

An external launcher or orchestrator (for example a Slurm wrapper that owns the allocation) can
ask matsim-agents to write the Quantum ESPRESSO inputs of a campaign through a stable command and
read back a JSON manifest, instead of importing engine functions or walking the output directory.
Site-specific values (account, paths, a convergence threshold) are passed through an overlay at
the point of use, so the launcher does not need a private copy of the campaign configuration.
Nothing is submitted and no `pw.x` runs.

## Commands

```bash
# Full-supercell campaign: SCF cells (one per structure and magnetic state) and NEB endpoint records
matsim-agents dft prepare campaign \
    --workflow-config examples/fusion_bcc_1024/campaign.yaml \
    --output-dir /path/to/campaign-inputs \
    --scf-profile hard-metal-conservative \
    --set slurm.account=ACCOUNT --set qe.conv_thr_ry=1e-9

# K-point convergence scan on the 128-atom test cell (k4 / k6 / k8 meshes)
matsim-agents dft prepare kconv --application examples/fusion_bcc_1024/application.yaml \
    --output-dir /path/to/kconv
```

| Option | Meaning |
| --- | --- |
| `--application FILE` | An application YAML; its `workflow_config` is the campaign file. Its workflow must be `full_supercell_campaign`. |
| `--workflow-config FILE` | The campaign YAML directly. Give exactly one of the two. |
| `--output-dir DIR` | Where the calculations are written (created if missing). |
| `--scf-profile NAME` | A named SCF-solver profile; identical to `--set qe.scf_profile=NAME`. |
| `--set KEY=VALUE` | One allow-listed override (repeatable); see below. |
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
| `campaign_id`, `scf_profile` | as configured, after the overlay |
| `config` | `path` and `sha256` of the configuration file read (the file, not the overlay) |
| `output_dir` | absolute path of the output directory |
| `provenance.overrides` | every override applied: `key`, `kind`, `value`, `file_value`, `source` |
| `provenance.env_substitutions` | every `${VAR}` that was resolved: `key`, `variable`, `used_default` |
| `calculations[]` | per calculation: `calc_id`, `kind`, `calc_dir`, `pw_in`, `pw_in_sha256`, `workload_json`, `status`, `atoms` |

`kind` is `scf` (a campaign cell), `k-convergence` (a scan mesh; also `mesh` and
`equivalent_full_cell_mesh`) or `neb` (an endpoint record: no `pw.in`, because NEB needs relaxed
endpoints first). `calc_dir`, `pw_in` and `workload_json` are relative to `output_dir`, so the
manifest stays valid when the directory is moved or archived; `pw_in` and `workload_json` are
`null` when no input was written (`status` then says why, for example `INPUT_BLOCKED: missing
pseudopotentials W,Ta` or `COMPETITION_SKIPPED`). `config.path` and `output_dir` record where the
run happened and are not reused as input paths.

When an overlay was used, `workload.json` carries the same override records in an optional
`overrides` field (`null` when the calculation was prepared without the verb; `[]` when the verb
ran and nothing was overridden). `schema_version` stays `1`: the field is additive.

## The overlay

The configuration file stays the single source of the science. A site changes only what differs
per site, through two mechanisms.

**`--set KEY=VALUE`** overrides one key from an allow-list. An unknown key, or a key that is never
overridable, stops the command with an error naming the key, before anything is written.

| Key | Kind | Value |
| --- | --- | --- |
| `campaign_id` | site | text |
| `slurm.account`, `slurm.qos`, `slurm.partition`, `slurm.job_name` | site | text (metadata only) |
| `slurm.nodes`, `slurm.max_concurrent_jobs` | site | positive integer (metadata only) |
| `slurm.walltime` | site | `HH:MM:SS` or `D-HH:MM:SS` (metadata only) |
| `qe.pseudo_dir`, `qe.pseudo_manifest` | site | path |
| `qe.scf_profile` | solver | a named profile (same as `--scf-profile`) |
| `qe.mixing_beta` | solver | number in (0, 1] |
| `qe.ecutwfc_ry`, `qe.ecutrho_ry`, `qe.degauss_ry` | physics | positive number |
| `qe.conv_thr_ry` | physics | positive number |
| `qe.smearing` | physics | a QE smearing name |
| `qe.kpts` | physics | three positive integers, `3,3,3` or `[3,3,3]` |

`site` keys do not change what is calculated. `solver` keys change how the SCF converges.
`physics` keys change the numbers, so they are on the list deliberately and are always recorded:
an override of any kind appears in `provenance.overrides` with the value in the file
(`file_value`) next to the value used. Never overridable: species and composition
(`parent_supercell`, `defects`, `transmutation`), magnetism, Hubbard terms, `qe.functional`,
`qe.pseudopotentials` and `numerical_qualification`. Edit the configuration file for those.

**`${VAR}` and `${VAR:-default}`** in the file's values for the keys above (and in `--set`
values) are resolved from the environment; `${VAR:-default}` uses the default when the variable
is unset or empty. A variable that is unset with no default is an error naming the key and the
variable, except for `qe.pseudo_dir` and `qe.pseudo_manifest`, which stay literal so the
missing-pseudopotential gate blocks the inputs (the existing behaviour of
`pseudo_dir: ${MATSIM_PSEUDO_DIR}`).

With no `--set`, no `--scf-profile` and no `${VAR}` in an allow-listed value, the loaded
configuration is exactly the file's. An explicit SCF profile, as before, takes precedence over the
file's `qe.mixing_beta`.

## Python API

```python
from matsim_agents.workflows.campaign_overlay import load_campaign
from matsim_agents.workflows.campaign_prepare import prepare_campaign_calculations

manifest = prepare_campaign_calculations(
    "campaign.yaml", "inputs", set_values=["qe.conv_thr_ry=1e-9"], scf_profile="default"
)
```
