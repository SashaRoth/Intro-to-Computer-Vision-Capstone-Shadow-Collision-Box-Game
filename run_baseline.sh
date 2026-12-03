#!/usr/bin/env bash
set -euo pipefail

# Usage: bash parameter_sweep.sh IMAGE1 IMAGE2 IMAGE3 IMAGE4 IMAGE5 IMAGE6
if [[ $# -lt 1 ]]; then
	echo "Usage: $0 IMAGE1...IMAGEN" >&2
	exit 1
fi

images=("$@")

# 6 × 10 × 10 = 600 combinations; run the first 500.
runs=0
for image in "${images[@]}"; do
	if (( runs == 16 )); then
		echo "Completed $runs runs."
		exit 0
	fi
	python baseline.py "$image"
	((runs += 1))
done

echo "Completed $runs runs."
