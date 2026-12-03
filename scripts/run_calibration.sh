#!/usr/bin/env bash
# Calibrate one cell in one command: record N_c-step full-generation rounds on calibration
# episodes, then compute the thresholds and write them into the config.
#
#   scripts/run_calibration.sh configs/pi0_vlabench.json vlabench "--episodes 0-4"
#   scripts/run_calibration.sh configs/pi0_libero_plus.json libero "--suite libero_10 --states 0-4 --perturb 0.10"
#
# Environment: SPECTAIL_PY (policy env python), SIM_PY (benchmark env python), PORT (default 8000).
# N_c is read from the config ("calibration_steps"); override with NC=<steps>.
set -euo pipefail
CONFIG=$1; BENCH=$2; EPISODES=${3:-}
NAME=$(basename "$CONFIG" .json); MODEL=${NAME%%_*}
OUT=${OUT:-outputs/calibration/$NAME}; PORT=${PORT:-8000}
PY=${SPECTAIL_PY:-python}; SIM=${SIM_PY:-python}
NC=${NC:-$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['calibration_steps'])" "$CONFIG")}
mkdir -p "$OUT"
$PY scripts/serve.py --config "$CONFIG" --method full_generation --steps "$NC" --record "$OUT/rounds" --port "$PORT" \
    > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until grep -q "server listening" "$OUT/server.log" 2>/dev/null; do
    kill -0 $SERVER 2>/dev/null || { cat "$OUT/server.log"; exit 1; }
    sleep 5
done
# shellcheck disable=SC2086
$SIM scripts/eval_$BENCH.py --model "$MODEL" --port "$PORT" --output "$OUT/episodes" $EPISODES
kill $SERVER; wait $SERVER 2>/dev/null || true
$PY scripts/calibrate.py --config "$CONFIG" --rounds "$OUT/rounds"
