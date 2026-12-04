#!/usr/bin/env bash
#SBATCH --account=lrn130
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:15:00
#SBATCH --job-name=qe-module-check
#SBATCH --output=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux/feature-tests/module-check-%j.out
# Si2 SCF through the generated GPU and CPU modulefiles (release 47ac73d3).
L=/lustre/orion/lrn130/proj-shared/mlupopa/DarioDemo/matsim-agents/external/quantum-espresso/lux
module reset >/dev/null 2>&1
module use ${L}/modulefiles
for fl in gpu cpu; do
    module load quantum-espresso/develop_omp5-${fl} 2>&1
    d=${L}/feature-tests/runs/module-check/${fl}; rm -rf $d; mkdir -p $d; cd $d
    cp ${L}/smoke-test/scf-tight.in scf.in; cp ${L}/smoke-test/Si.pz-vbc.UPF .
    echo "== ${fl}: $(which pw.x) QE_ROOT=${QE_ROOT} OMP_TARGET_OFFLOAD=${OMP_TARGET_OFFLOAD:-unset}"
    if [[ ${fl} == gpu ]]; then g=(--gpus-per-task=1); else g=(); fi
    srun -n 1 "${g[@]}" pw.x -in scf.in > out 2> err; echo "exit=$?"
    grep -E '^!|P=' out
done
