#!/usr/bin/env bash
set -u

trap 'exit 130' INT
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." || exit 1

python_bin=/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

datasets=(HOT3D SynGraspXL)
failures=()

for dataset in "${datasets[@]}"; do
    printf '\nBuilding %s proximity field\n' "$dataset"
    if "$python_bin" "data/scripts/build_proximity_field/build_proximity_field_${dataset}.py"; then
        printf 'Completed %s\n' "$dataset"
    else
        status=$?
        failures+=("$dataset (exit $status)")
        printf 'Build failed for %s (exit %d). Continuing.\n' "$dataset" "$status" >&2
    fi
done

if (( ${#failures[@]} > 0 )); then
    printf '\nFailed builds:\n' >&2
    printf '  %s\n' "${failures[@]}" >&2
    exit 1
fi

printf '\nAll %d proximity field builds completed.\n' "${#datasets[@]}"
