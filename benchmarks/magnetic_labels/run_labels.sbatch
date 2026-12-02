#!/bin/bash
#SBATCH -J mag-labels
#SBATCH -p batch
#SBATCH -N 4
#SBATCH -t 02:00:00
#SBATCH -o mag-labels-%j.out
#SBATCH -e mag-labels-%j.err
# Usage: sbatch -A <acct> run_labels.sbatch <repo> <labels_dir>
# Runs every pw.in under <labels_dir> (magnetic states first), one node per SCF, skipping done ones.
set -uo pipefail
REPO="$1"; DIR="$2"
STEP="$REPO/deployments/frontier/launchers/_qe-step-frontier.sh"
PW="$REPO/external/quantum-espresso/install-gpu/bin/pw.x"
done_ok() { grep -q "convergence has been achieved" "$1/pw.out" 2>/dev/null && grep -q "JOB DONE" "$1/pw.out"; }
export -f done_ok
run_one() {
  d="$1"
  if done_ok "$d"; then echo "skip $d"; return; fi
  t0=$(date +%s)
  bash "$STEP" "$d" "$PW" "$d/pw.in" 1 8 7 > "$d/pw.out" 2> "$d/pw.err"
  rm -rf "$d/tmp"
  if done_ok "$d"; then s=ok; else s=FAIL; fi
  echo "$s $d $(( $(date +%s) - t0 ))s"
  [[ $s == ok ]]
}
export -f run_one; export STEP PW
{ ls -d "$DIR"/*-antiferromagnetic "$DIR"/*-ferromagnetic; ls -d "$DIR"/*-nonmagnetic; } \
  | xargs -P "$SLURM_JOB_NUM_NODES" -I{} bash -c 'run_one {}'
