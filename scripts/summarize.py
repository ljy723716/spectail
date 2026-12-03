"""Success rate and latency of evaluation runs.

    python scripts/summarize.py outputs/pi0_vlab/full_generation outputs/pi0_vlab/spectail

Each directory is the --output of eval_vlabench.py or eval_libero_plus.py (LIBERO-Plus suites may
be given as several directories; they are pooled when passed with --pool).
ms/step = model computation time of all rounds (server-side total_ms) / executed actions.
Latency is only meaningful for runs served with --compile --busy-poll on an otherwise idle GPU.
"""
import argparse
import json
from pathlib import Path


def load(directory):
    directory = Path(directory)
    episodes = json.loads((directory / "episodes.json").read_text())
    rounds = [json.loads(line) for line in (directory / "rounds.jsonl").open()]
    return episodes, rounds


def summarize(episodes, rounds):
    counted = [e for e in episodes if e.get("success") is not None]   # VLABench: physics errors excluded
    compute = sum(r["timing"]["total_ms"] for r in rounds)
    steps = sum(r["executed"] for r in rounds)
    row = dict(episodes=len(counted), successes=sum(bool(e["success"]) for e in counted),
               ms_per_step=compute / steps if steps else None, mean_steps_per_round=steps / len(rounds) if rounds else None)
    row["success_rate"] = row["successes"] / row["episodes"] if row["episodes"] else None
    if counted and "progress_score" in counted[0]:
        row["progress_score"] = sum(e["progress_score"] for e in counted) / len(counted)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--pool", action="store_true", help="Pool all directories into one row")
    args = parser.parse_args()
    groups = [args.runs] if args.pool else [[run] for run in args.runs]
    for group in groups:
        episodes, rounds = [], []
        for run in group:
            e, r = load(run)
            episodes += e
            rounds += r
        row = summarize(episodes, rounds)
        print(json.dumps({"runs": group, **{k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}}))


if __name__ == "__main__":
    main()
