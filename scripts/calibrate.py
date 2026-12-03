"""Calibrate SpecTail's per-action thresholds for one cell and write them into its config.

Step 1 (data). Run calibration episodes with the full-generation baseline at N_c steps, recording
every round (see scripts/run_calibration.sh, which runs steps 1 and 2 in one command):

    python scripts/serve.py --config configs/pi0_vlabench.json --method full_generation \
        --steps <N_c> --record outputs/calib/pi0_vlabench/rounds
    python scripts/eval_vlabench.py --model pi0 --episodes 0-4 --output outputs/calib/pi0_vlabench/episodes

Step 2 (this script). Offline thresholds from the recorded rounds:

    python scripts/calibrate.py --config configs/pi0_vlabench.json --rounds outputs/calib/pi0_vlabench/rounds

N (the step count of the reference samples) defaults to the config's baseline_steps.
"""
import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

import numpy as np

from spectail import calibration as cal
from spectail.config import load_cell
from spectail.factory import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--rounds", required=True, type=Path, help="Directory written by serve.py --record")
    parser.add_argument("--steps", type=int, help="N of the reference samples (default: baseline_steps)")
    parser.add_argument("--limit", type=int, help="Use only the first N rounds (quick check; config is not changed)")
    parser.add_argument("--output", type=Path, help="Per-round results (default: <rounds>/../calibration.json)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    cell = load_cell(args.config)
    spectail = cell.spectail
    window, t_v = spectail.window, spectail.t_v
    steps = args.steps or cell.baseline_steps
    paths, plans = cal.load_rounds(args.rounds, window)
    if args.limit:
        paths = paths[:args.limit]
    logging.info("%d recorded rounds, %d with a draft of >= %d actions", len(plans), len(paths), window)
    model = build_model(cell, device=args.device)
    ops = (cal.XVLACalibration(model, window, cal.xvla_scale(plans)) if cell.model == "xvla"
           else cal.PiCalibration(model, window))
    rows = []
    for index, path in enumerate(paths):
        observation, draft = cal.read_round(path)
        rows.append(cal.process_round(ops, observation, draft, t_v, steps, args.seed + index))
        logging.info("round %d/%d L_old=%d L_ref=%s", index + 1, len(paths), rows[-1]["old_length"],
                     rows[-1]["refined_lengths"].tolist())
    result = cal.thresholds(rows)
    result.update(metric=ops.metric(), reference_steps=steps, t_v=t_v, rounds_dir=str(args.rounds.resolve()),
                  date=datetime.now(timezone.utc).isoformat())
    output = args.output or args.rounds.parent / "calibration.json"
    output.write_text(json.dumps(dict(result=result, rounds=[
        dict(path=str(p), feasible=r["feasible"].tolist(), radius=r["radius"].tolist(), change=r["change"].tolist())
        for p, r in zip(paths, rows)]), indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("phi", "threshold", "rounds", "feasible_actions")}))
    if not args.limit:
        data = json.loads(args.config.read_text(encoding="utf-8"))
        data["spectail"].update(threshold=result["threshold"], metric={**data["spectail"].get("metric", {}), **result["metric"]})
        data["spectail"]["calibration"] = {k: result[k] for k in ("phi", "Rc", "rounds", "feasible_actions",
                                                                    "reference_steps", "date")}
        args.config.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        logging.info("Updated %s", args.config)


if __name__ == "__main__":
    main()
