#!/bin/bash
set -euo pipefail

########################################
# Usage:
#   bash submit_all_ckpts.sh <partition> <root_dir>
#
# Example:
#   bash submit_all_ckpts.sh P2 /shared/s1/models/my_model
########################################

partition="${1:-}"
root_dir="${2:-}"

if [[ -z "$partition" || -z "$root_dir" ]]; then
    echo "Usage: $0 <partition> <root_dir>"
    exit 1
fi

if [[ ! -d "$root_dir" ]]; then
    echo "Error: root_dir does not exist: $root_dir"
    exit 1
fi

script_name="eval_${partition}.sh"

if [[ ! -f "$script_name" ]]; then
    echo "Error: Slurm script not found: $script_name"
    exit 1
fi

echo "============================================="
echo "Partition : $partition"
echo "Root dir  : $root_dir"
echo "Script    : $script_name"
echo "============================================="
echo

count=0

# -L : symlink directory도 따라감
while IFS= read -r -d '' p; do
  base="$(basename "$p")"
  [[ "$base" =~ ^checkpoint-[0-9]+$ ]] || continue

  echo "Submitting: $p"
  sbatch "$script_name" "$p"
  ((++count))
done < <(find -L "$root_dir" -type d -name 'checkpoint-*' -print0 | sort -z -V)

echo "Done. Submitted $count jobs."
