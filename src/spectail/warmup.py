"""Warm-up before timing: run every round path on a static observation until no new graph appears.

With CUDA graphs, each sequence of compiled calls inside a round is recorded separately,
so the warm-up forces every verifier outcome once (decisions are overridden only here).
"""
from __future__ import annotations

import numpy as np
import torch

from spectail.method import SpecTail


def graph_state():
    if not torch.cuda.is_available():
        return {}
    from torch._dynamo.utils import counters
    from torch._inductor import cudagraph_trees
    manager = cudagraph_trees.get_manager(torch.cuda.current_device(), create_if_none_exists=False)
    return {"unique_graphs": int(counters["stats"]["unique_graphs"]),
            "cuda_graph_recordings": int(manager.graph_counter.__reduce__()[1][0]) if manager else 0}


def _static(observation):
    return {k: v for k, v in observation.items() if k not in ("__command__", "__reset__", "__seed__")}


def _rti_falcon_cycle(policy, observation):
    """Initial round, then every (buffer size, start) route of Falcon (or plain RTI-DP rounds)."""
    from spectail.compare.rti_falcon import Entry
    static, window = _static(observation), policy.config.window
    policy.reset()
    # Keep every produced sample of the first round, so each reusable time is available below.
    policy.buffer.capacity = len(policy.config.grid)
    policy.infer({**static, "__executed_steps__": 0})
    bank = list(policy.buffer)
    policy.buffer.capacity = policy.config.buffer_size
    for size, start in policy.warmup_routes():
        if size is not None:
            chosen = bank[-size:]
            if start != 1 and not any(e.t == start for e in chosen):
                chosen[0] = next(e for e in bank if e.t == start)
            policy.buffer[:] = [Entry(e.x.clone(), e.t, e.round_index, e.state) for e in chosen]
        policy._forced_start = start
        policy.infer({**static, "__executed_steps__": window})
    policy._forced_start = None


def warmup(policy, observation, max_cycles=6):
    from spectail.compare.rti_falcon import RTIFalcon
    model = policy.model
    rng_state = model.rng.get_state()
    if isinstance(policy, RTIFalcon):
        records, stable = [], 0
        try:
            for cycle in range(max_cycles if model.compiled else 1):
                before = graph_state()
                _rti_falcon_cycle(policy, observation)
                after = graph_state()
                delta = {k: after[k] - before.get(k, 0) for k in after}
                records.append(dict(cycle=cycle + 1, new_graphs=delta))
                stable = stable + 1 if not any(delta.values()) else 0
                if stable >= 2 or not model.compiled:
                    break
            else:
                raise RuntimeError(f"Warm-up did not stabilise: {records}")
        finally:
            policy._forced_start = None
            policy.reset()
            model.rng.set_state(rng_state)
        return {"actions": np.empty((0, 7), dtype=np.float32), "warmup_cycles": records}
    if isinstance(policy, SpecTail):
        w = policy.config.window
        # None = the route is a regeneration; (s, sensitive) forces the verifier outcome.
        routes = (None, (w, False), (w, False), (w, False), None, (5, False), None,
                  (0, False), (0, True), (w, True), (5, True), None)
        redo = [None] + (list(range(len(routes))) if policy.config.orientation_rule else [])
    else:
        routes, redo = (None, None, None), [None]
    records, stable = [], 0
    try:
        for cycle in range(max_cycles if model.compiled else 1):
            before = graph_state()
            for redo_at in redo:
                policy.reset()
                executed = 0
                for position, forced in enumerate(routes):
                    if isinstance(policy, SpecTail):
                        policy._forced_decision = forced
                        policy._forced_orientation = (position == redo_at) if policy.config.orientation_rule else None
                    response = policy.infer({**_static(observation), "__executed_steps__": executed})
                    executed = len(response["actions"])
            after = graph_state()
            delta = {k: after[k] - before.get(k, 0) for k in after}
            records.append(dict(cycle=cycle + 1, new_graphs=delta))
            stable = stable + 1 if not any(delta.values()) else 0
            if stable >= 2 or not model.compiled:
                break
        else:
            raise RuntimeError(f"Warm-up did not stabilise: {records}")
    finally:
        if isinstance(policy, SpecTail):
            policy._forced_decision = policy._forced_orientation = None
        policy.reset()
        model.rng.set_state(rng_state)
    return {"actions": np.empty((0, 7), dtype=np.float32), "warmup_cycles": records}
