"""Start a policy server for one model x benchmark cell.

    python scripts/serve.py --config configs/pi0_vlabench.json --method spectail --compile
    python scripts/serve.py --config configs/pi0_vlabench.json --method full_generation --steps 10
    python scripts/serve.py --config configs/pi0_vlabench.json --method falcon --eps 0.03

Comparison-method settings default to the "baselines" block of the config.
"""
import argparse
import logging

from spectail.config import load_cell
from spectail.factory import METHODS, build_policy
from spectail.serving.server import serve


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="configs/<model>_<benchmark>.json")
    parser.add_argument("--method", choices=METHODS, default="spectail")
    parser.add_argument("--checkpoint", help="Override the checkpoint path of the config")
    parser.add_argument("--steps", type=int, help="full_generation / rti_dp / falcon: denoising steps N (default from config)")
    parser.add_argument("--window", type=int, help="Baselines: actions executed per round (default: h)")
    parser.add_argument("--record", help="full_generation: save every round for calibration (scripts/calibrate.py)")
    parser.add_argument("--rti-start", type=float, help="rti_dp: start time t'")
    parser.add_argument("--eps", type=float, help="falcon: distance threshold")
    parser.add_argument("--ace", help="vla_rolling: ACE checkpoint")
    parser.add_argument("--compile", action="store_true", help="torch.compile all model stages (use for timing)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--busy-poll", action="store_true",
                        help="Keep the CPU busy between rounds (stable latency measurements)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cell = load_cell(args.config, checkpoint=args.checkpoint)
    options = {"rti_dp": dict(rti_start=args.rti_start, steps=args.steps), "falcon": dict(eps=args.eps, steps=args.steps),
               "vla_rolling": dict(ace=args.ace), "full_generation": dict(record=args.record)}.get(args.method, {})
    policy = build_policy(cell, args.method, steps=args.steps, window=args.window, device=args.device,
                          compile_model=args.compile, seed=args.seed, **options)
    serve(policy, args.host, args.port, busy_poll=args.busy_poll)


if __name__ == "__main__":
    main()
