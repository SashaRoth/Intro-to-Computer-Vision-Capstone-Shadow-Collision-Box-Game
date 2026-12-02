#!/usr/bin/env bash
set -euo pipefail

# Usage: bash parameter_sweep.sh IMAGE1 IMAGE2 IMAGE3 IMAGE4 IMAGE5 IMAGE6
if [[ $# -ne 6 ]]; then
	echo "Usage: $0 IMAGE1 IMAGE2 IMAGE3 IMAGE4 IMAGE5 IMAGE6" >&2
	exit 1
fi

images=("$@")
sigmas=(1 2 3 4 5 6 7 8 9 10)
shifts=(5 10 15 20 25 30 35 40 45 50)

# 6 × 10 × 10 = 600 combinations; run the first 500.
runs=0
for image in "${images[@]}"; do
	for sigma in "${sigmas[@]}"; do
		for shift in "${shifts[@]}"; do
			if (( runs == 500 )); then
				echo "Completed $runs runs."
				exit 0
			fi
			python pipeline.py "$image" "$sigma" "$shift"
			((runs += 1))
		done
	done
done

echo "Completed $runs runs."
