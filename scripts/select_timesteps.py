"""Offline data for choosing the verification (t_v) and refinement (t_r) timesteps.

Uses the same recorded rounds as scripts/calibrate.py (full generation with N_c steps). For every
t = 0.1 ... 1.0 the draft is noised at t and one action-head pass gives the estimate. Draft actions
are labelled reusable / refinable / discard as in calibration.

t_v: catch_rate = share of "discard" actions flagged when the threshold wrongly discards 5% of
     usable actions (AUC also given). Choose the smallest t after which catch_rate stops rising:
     a larger t_v sees less of the draft and in multimodal rounds may average two routes.
t_r: deviated_brought_back = share of "refinable" actions that the one-step estimate brings back
     within the range of the draft's route; route_kept_* = share of estimates that stay on the
     draft's route (all multimodal rounds / drafts on a minority route). Choose the turning point:
     larger t_r corrects more deviation but moves more drafts to another route.

    python scripts/select_timesteps.py --config configs/pi0_libero_plus.json --rounds outputs/calibration/pi0_libero_plus/rounds
"""
import argparse
import json
import logging
from pathlib import Path

from spectail import calibration as cal
from spectail.config import load_cell
from spectail.factory import build_model

COLUMNS = ("t", "catch_rate", "auc", "deviated_brought_back", "route_kept_multimodal", "route_kept_minority")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--rounds", required=True, type=Path)
    parser.add_argument("--steps", type=int, help="N of the reference samples (default: baseline_steps)")
    parser.add_argument("--window", type=int, help="h (default: the config's SpecTail window)")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, help="default: <rounds>/../timesteps.json")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20261023)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cell = load_cell(args.config)
    window = args.window or cell.spectail.window
    paths, plans = cal.load_rounds(args.rounds, window)
    paths = paths[:args.limit] if args.limit else paths
    model = build_model(cell, device=args.device)
    ops = (cal.XVLACalibration(model, window, cal.xvla_scale(plans)) if cell.model == "xvla"
           else cal.PiCalibration(model, window))
    rows = []
    for index, path in enumerate(paths):
        observation, draft = cal.read_round(path)
        rows.append(cal.timestep_round(ops, observation, draft, args.steps or cell.baseline_steps, args.seed + index))
        logging.info("round %d/%d", index + 1, len(paths))
    table, counts = cal.timestep_tables(rows)
    output = args.output or args.rounds.parent / "timesteps.json"
    finite = [{k: (None if v != v else v) for k, v in row.items()} for row in table]   # NaN (empty group) -> null
    output.write_text(json.dumps(dict(counts=counts, table=finite), indent=2), encoding="utf-8")
    print(json.dumps(counts))
    print("  ".join(f"{c:>22}" for c in COLUMNS))
    for row in table:
        print("  ".join(f"{row[c]:>22.3f}" for c in COLUMNS))


if __name__ == "__main__":
    main()
