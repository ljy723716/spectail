"""Run LIBERO episodes against a running policy server (scripts/serve.py).

LIBERO-Plus (main results): the 1000-task list samples 250 perturbed tasks per suite; each task
runs once from its official initial state 0.

    python scripts/eval_libero.py --model pi0 --suite libero_spatial --output outputs/pi0_lp/spectail/libero_spatial

LIBERO-10 with object perturbation (robustness experiment and LIBERO calibration; needs the original
LIBERO install): every task of the suite from initial states a..b; the target object is moved 10 cm
once while the arm approaches it.

    python scripts/eval_libero.py --model pi05 --suite libero_10 --states 0-49 --perturb 0.10 --output ...

Set a separate LIBERO_CONFIG_PATH for the original LIBERO install. The paper's open-loop baseline is
`serve.py --method full_generation --window 29` (SpecTail's mean executed actions per generation).

Policy seed = 7 + 100 * task_id + initial_state. Outputs: manifest.json, rounds.jsonl, episodes.json, result.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import numpy as np
from spectail.clients.connection import PolicyClient

from spectail.clients import libero_plus as lp
from spectail.clients.libero_perturb import Perturbation

ROOT = Path(__file__).resolve().parents[1]


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json), encoding="utf-8")
    tmp.replace(path)


def task_list(path, suite_name, suite, limit=None):
    rows = [row for row in json.loads(path.read_text(encoding="utf-8"))["tasks"] if row["suite"] == suite_name]
    for row in rows:
        if suite.get_task(row["task_id"]).name != row["task_name"]:
            raise ValueError(f"Task list does not match the installed LIBERO-Plus: {row}")
    return rows[:limit] if limit else rows


def run_episode(client, env, row, init_state, prompt, args, warm, round_log):
    seed = lp.ENV_SEED + 100 * row["task_id"] + row["initial_state_idx"]
    np.random.seed(seed)
    env.seed(lp.ENV_SEED)
    env.reset()
    obs = env.set_init_state(init_state)
    for _ in range(lp.STABILIZATION_STEPS):
        obs, _, _, _ = env.step(lp.DUMMY_ACTION)
    proprio = lp.XVLAProprio(env) if args.model == "xvla" else None
    perturbation = Perturbation(env, obs, seed, args.perturb) if args.perturb else None
    episode = dict(row, seed=seed, prompt=prompt, success=False, control_steps=0, rounds=0)
    limit, executed, done = lp.SUITE_CONTROL_STEPS[args.suite], 0, False
    while episode["control_steps"] < limit and not done:
        if args.model == "xvla":
            element = lp.xvla_observation(obs, prompt, proprio)
        else:
            element = (lp.pi0_observation if args.model == "pi0" else lp.pi05_observation)(obs, prompt)
        element = lp.request(element, executed, episode["rounds"] == 0, seed)
        if not warm["done"]:
            started = time.perf_counter()
            warm["response"] = client.infer({**element, "__command__": "warmup"})
            warm.update(done=True, wall_ms=(time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        response = client.infer(element)
        roundtrip_ms = (time.perf_counter() - started) * 1000
        raw = np.asarray(response["actions"])
        actions = lp.xvla_controls(raw) if args.model == "xvla" else raw
        executed = 0
        for action in actions:
            if episode["control_steps"] >= limit or done:
                break
            if perturbation is not None:
                perturbation.maybe_apply(obs, episode["control_steps"])
            obs, _, done, _ = env.step(action.tolist())
            executed += 1
            episode["control_steps"] += 1
        if proprio is not None:
            proprio.update(raw, executed)
        record = {k: v for k, v in response.items() if k != "actions"}
        record.update(task_id=row["task_id"], initial_state=row["initial_state_idx"], round=episode["rounds"],
                      executed=executed, roundtrip_ms=roundtrip_ms, actions=raw)
        round_log.write(json.dumps(record, default=_json) + "\n")
        episode["rounds"] += 1
    episode["success"] = bool(done)
    if perturbation is not None:
        episode["perturbation"] = perturbation.record
    return episode


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=("pi0", "pi05", "xvla"))
    parser.add_argument("--suite", required=True, choices=tuple(lp.SUITE_CONTROL_STEPS))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--task-list", type=Path, default=ROOT / "data" / "libero_plus_tasks_1000.json",
                        help="LIBERO-Plus task list (ignored with --states)")
    parser.add_argument("--limit", type=int, help="Task-list mode: only the first N tasks of the suite")
    parser.add_argument("--states", help="Run every task of the suite from initial states a-b instead of the task list")
    parser.add_argument("--perturb", type=float, default=0.0, help="Move the target object by this many metres (0 = off)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.perturb and not args.states:
        parser.error("--perturb is defined for the initial-state mode (--states)")

    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[args.suite]()
    if args.states:
        if suite.n_tasks != 10:
            raise ValueError("--states runs the ten tasks of an original LIBERO suite; install LIBERO, not LIBERO-Plus")
        first, last = (int(x) for x in args.states.split("-"))
        rows = [dict(suite=args.suite, task_id=t, task_name=suite.get_task(t).name, initial_state_idx=s)
                for t in range(suite.n_tasks) for s in range(first, last + 1)]
        source = dict(states=args.states, perturb_m=args.perturb)
    else:
        rows = task_list(args.task_list, args.suite, suite, args.limit)
        source = dict(task_list=str(args.task_list), task_list_sha256=hashlib.sha256(args.task_list.read_bytes()).hexdigest())
    client = PolicyClient(args.host, args.port)
    server = client.get_server_metadata()
    if server.get("model") != args.model:
        raise ValueError(f"Server runs {server.get('model')}, client expects {args.model}")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "manifest.json", dict(suite=args.suite, model=args.model, episodes=len(rows),
                                                   server=server, **source))

    episodes, warm = [], dict(done=False)
    with (args.output / "rounds.jsonl").open("w", encoding="utf-8", buffering=1) as round_log:
        for task_id in dict.fromkeys(r["task_id"] for r in rows):
            env, prompt = lp.make_env(suite.get_task(task_id))
            states = suite.get_task_init_states(task_id)
            try:
                for row in (r for r in rows if r["task_id"] == task_id):
                    episodes.append(run_episode(client, env, row, states[row["initial_state_idx"]], prompt,
                                                args, warm, round_log))
                    write_json(args.output / "episodes.json", episodes)
                    logging.info("task %d state %d success=%s steps=%d rounds=%d (%d/%d)", task_id,
                                 row["initial_state_idx"], episodes[-1]["success"], episodes[-1]["control_steps"],
                                 episodes[-1]["rounds"], sum(e["success"] for e in episodes), len(episodes))
            finally:
                env.close()
    write_json(args.output / "warmup.json", warm)
    write_json(args.output / "result.json", dict(
        suite=args.suite, episodes=len(episodes), successes=sum(e["success"] for e in episodes),
        success_rate=sum(e["success"] for e in episodes) / max(len(episodes), 1)))


if __name__ == "__main__":
    main()
