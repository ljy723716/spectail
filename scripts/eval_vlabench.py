"""Run VLABench (track 1, in distribution) episodes against a running policy server (scripts/serve.py).

    VLABENCH_ROOT=/path/to/VLABench/VLABench python scripts/eval_vlabench.py --model pi0 \
        --episodes 0-49 --output outputs/pi0_vlab/spectail

Uses the official Evaluator (fixed episode configs, task step limits and metrics). Episodes that hit a
MuJoCo PhysicsError are excluded from all metrics. Policy seed = 7 + 100 * task_id + episode_idx.
Outputs: manifest.json, rounds.jsonl, episodes.json, result.json (official metrics).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from spectail.clients.connection import PolicyClient

from spectail.clients import vlabench as vb


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, default=_json), encoding="utf-8")


def official_evaluator():
    # Load evaluator/base.py directly: the package __init__ imports unrelated policies.
    import VLABench.robots.single_arm.franka  # noqa: F401  (registers the robot)
    import VLABench.tasks  # noqa: F401
    path = Path(os.environ["VLABENCH_ROOT"]) / "evaluation/evaluator/base.py"
    spec = importlib.util.spec_from_file_location("vlabench_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Evaluator


class EpisodeAborted(BaseException):
    """Not an Exception, so the official evaluator's per-episode handler does not swallow it."""


def make_evaluator(args, client, track, tasks):
    from dm_control.rl.control import PhysicsError
    from VLABench.envs import load_env

    class Evaluator(official_evaluator()):
        def __init__(self):
            super().__init__(tasks=tasks, n_episodes=args.count, episode_config=track, max_substeps=vb.MAX_SUBSTEPS[args.model],
                             metrics=["success_rate", "progress_score", "intention_score"],
                             save_dir=str(args.output / "official"), visulization=False)
            self.task_ids = {name: i for i, name in enumerate(track)}
            self.episodes, self.physics_errors, self.warm = [], [], None

        def compute_metric(self, infos):
            return super().compute_metric([info for info in infos if info is not None])

        def evaluate_single_episode(self, agent, task_name, episode_id, episode_config, seed=42,
                                    max_episode_length=200, **kwargs):
            index = args.start + episode_id
            episode_config = self.episode_config[task_name][index]
            task_id = self.task_ids[task_name]
            seed = 7 + 100 * task_id + index
            np.random.seed(seed)
            random.seed(seed)
            episode = dict(task_name=task_name, task_id=task_id, episode_idx=index, seed=seed,
                           success=False, control_steps=0, rounds=0)
            env = None
            try:
                env = load_env(task_name, episode_config=episode_config, random_init=False, eval=self.eval_unseen,
                               run_mode="eval")
                env.reset()
                obs = env.get_observation(require_pcd=False)
                success, executed = False, 0
                build = vb.xvla_observation if args.model == "xvla" else vb.pi_observation
                while episode["control_steps"] < max_episode_length and not success:
                    element = {**build(obs, env.task.get_instruction()), "__executed_steps__": executed}
                    if episode["rounds"] == 0:
                        element.update(__reset__=True, __seed__=seed)
                    if self.warm is None:
                        started = time.perf_counter()
                        response = client.infer({**element, "__command__": "warmup"})
                        self.warm = dict(response=response, wall_ms=(time.perf_counter() - started) * 1000)
                    started = time.perf_counter()
                    response = client.infer(element)
                    roundtrip_ms = (time.perf_counter() - started) * 1000
                    actions = np.asarray(response["actions"], dtype=np.float32)
                    executed = 0
                    for action in actions:
                        if episode["control_steps"] >= max_episode_length or success:
                            break
                        success = vb.step(env, action, self.max_substeps, self.tolerance)
                        obs = env.get_observation(require_pcd=False)
                        executed += 1
                        episode["control_steps"] += 1
                    record = {k: v for k, v in response.items() if k != "actions"}
                    record.update(task_name=task_name, episode_idx=index, round=episode["rounds"],
                                  executed=executed, roundtrip_ms=roundtrip_ms, actions=actions)
                    self.round_log.write(json.dumps(record, default=_json) + "\n")
                    episode["rounds"] += 1
                info = dict(task=task_name, success=success, consumed_step=episode["control_steps"] - int(success),
                            intention_score=float(env.get_intention_score(threshold=self.intention_score_threshold)),
                            progress_score=float(env.get_task_progress()))
                episode.update(success=success, progress_score=info["progress_score"],
                               intention_score=info["intention_score"])
                return info
            except PhysicsError as error:
                episode.update(success=None, physics_error=str(error))
                self.physics_errors.append(dict(task_name=task_name, episode_idx=index))
                return None
            except Exception as error:
                # The official evaluator would count any error (e.g. a lost server) as a failed episode.
                raise EpisodeAborted(f"{task_name} episode {index}: {error!r}") from error
            finally:
                if env is not None:
                    env.close()
                self.episodes.append(episode)
                write_json(args.output / "episodes.json", self.episodes)

    return Evaluator()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=("pi0", "pi05", "xvla"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", help="Track-1 task names (default: all ten)")
    parser.add_argument("--episodes", default="0-49", help="Episode range a-b (inclusive) of each task")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    args.start, last = (int(x) for x in args.episodes.split("-"))
    args.count = last - args.start + 1

    root = Path(os.environ["VLABENCH_ROOT"])
    track = json.loads((root / "configs/evaluation/tracks/track_1_in_distribution.json").read_text())
    tasks = args.tasks or list(track)
    if any(t not in track for t in tasks) or not 0 <= args.start <= last < min(len(track[t]) for t in tasks):
        parser.error("Unknown task or episode range outside the track")
    client = PolicyClient(args.host, args.port)
    server = client.get_server_metadata()
    if server.get("model") != args.model:
        raise ValueError(f"Server runs {server.get('model')}, client expects {args.model}")
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "manifest.json", dict(model=args.model, tasks=tasks, episodes=args.episodes,
                                                   max_substeps=vb.MAX_SUBSTEPS[args.model], server=server))

    evaluator = make_evaluator(args, client, track, tasks)
    with (args.output / "rounds.jsonl").open("w", encoding="utf-8", buffering=1) as evaluator.round_log:
        class Agent:
            name = "spectail_client"

            def reset(self):
                pass

        metrics = evaluator.evaluate(Agent())
    write_json(args.output / "warmup.json", evaluator.warm)
    write_json(args.output / "result.json", dict(
        metrics=metrics, episodes=len(evaluator.episodes), physics_errors=evaluator.physics_errors,
        successes=sum(e["success"] is True for e in evaluator.episodes)))


if __name__ == "__main__":
    main()
