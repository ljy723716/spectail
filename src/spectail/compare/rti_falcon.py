"""RTI-DP and Falcon, re-implemented on the same model adapters as SpecTail.

Both start each new chunk from something other than pure noise and then denoise on the
baseline's N-step grid t = 1, 1 - 1/N, ..., 0:

RTI-DP   The unexecuted tail of the previous chunk, shifted forward by the window and padded
         with its last action, is treated as the sample at time t' and denoised from there.
Falcon   Every intermediate sample x_t (0 < t < 1) of earlier rounds enters a small buffer. Each
         round, one batched action-head pass under the new observation gives the clean estimate
         of every entry. Entries whose estimate lies within eps of the previous chunk's tail (and
         t > t_min) are candidates; the one with the smallest t is denoised from its time. With
         probability `explore`, or without candidates, the round starts from fresh noise.

Times label the sample (1 = noise). A new noise sample is drawn in every Falcon round even when
an entry is reused, so the noise stream stays aligned with full generation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import time

import numpy as np
import torch

from spectail.models.base import Timer


@dataclass(frozen=True)
class RTIFalconConfig:
    """group: "rti_dp" or "falcon". steps: N of the time grid. window: actions executed per round.

    rti_start:   t' of RTI-DP (on the grid).
    eps:         Falcon distance threshold (0 = always generate from noise; used for calibration).
    buffer_size, t_min, explore: Falcon buffer capacity, lowest reusable time, exploration rate.
    binarize_gripper: RTI-DP issues a binary gripper command (clip as in the official code).
    """

    group: str
    steps: int
    window: int
    rti_start: float | None = None
    eps: float | None = None
    buffer_size: int = 5
    t_min: float = 0.3
    explore: float = 0.1
    binarize_gripper: bool = False

    def __post_init__(self):
        if self.group not in ("rti_dp", "falcon"):
            raise ValueError("group must be rti_dp or falcon")
        if self.group == "rti_dp" and (self.rti_start is None or not 0 < self.rti_start < 1
                                       or abs(self.rti_start * self.steps - round(self.rti_start * self.steps)) > 1e-8):
            raise ValueError("rti_start must be an interior point of the time grid")
        if self.group == "falcon" and (self.eps is None or not np.isfinite(self.eps) or self.eps < 0):
            raise ValueError("Falcon needs a finite eps >= 0")
        if self.buffer_size < 1 or not 0 <= self.t_min < 1 or not 0 <= self.explore <= 1:
            raise ValueError("Invalid Falcon buffer settings")

    @property
    def grid(self):
        return tuple(round(1 - i / self.steps, 10) for i in range(self.steps + 1))


def grid_from(grid, start):
    return tuple(t for t in grid if t <= start + 1e-8)


def tail_distance(estimates, reference, window, dims, euler_scale=None):
    """Mean distance between each estimate and the reference's unexecuted tail (first `dims` dims)."""
    length = reference.shape[0] - window
    diff = (np.asarray(estimates, np.float64)[:, :length, :dims] - np.asarray(reference, np.float64)[None, window:, :dims])
    if euler_scale is not None:  # absolute Euler angles: wrap the difference in radians
        scale = np.asarray(euler_scale, np.float64)
        diff[:, :, 3:6] = (np.pi - np.remainder(np.pi - diff[:, :, 3:6] * scale, 2 * np.pi)) / scale
    return np.linalg.norm(diff.reshape(len(diff), -1), axis=1) / (length * dims)


def choose(distances, times, eps, draw, *, t_min, explore, top=20):
    """Index of the buffer entry to reuse, or None for fresh noise."""
    if eps == 0 or draw < explore:
        return None
    candidates = [i for i, (d, t) in enumerate(zip(distances, times)) if d <= eps and t > t_min]
    candidates = sorted(candidates, key=lambda i: (distances[i], i))[:top]
    return min(candidates, key=lambda i: (times[i], distances[i], i)) if candidates else None


@dataclass
class Entry:
    x: torch.Tensor
    t: float
    round_index: int
    state: np.ndarray | None = None


class Buffer(list):
    """Fixed capacity; the oldest slot is dropped first, then ordered by (round, |t - t_min|)."""

    def __init__(self, capacity, t_min):
        super().__init__()
        self.capacity, self.t_min = capacity, t_min

    def add(self, entry):
        if len(self) >= self.capacity:
            self.pop(0)
        self.append(entry)
        self.sort(key=lambda e: (e.round_index, -abs(e.t - self.t_min)))


# --------------------------------------------------------------------------- model operations


class PiOps:
    """pi0 / pi0.5: samples are normalized model actions; Euler steps with the velocity field."""

    def __init__(self, model, grid):
        from spectail.models.openpi import expand_kv_cache
        from openpi import transforms
        self.model, self.grid, self._expand = model, grid, expand_kv_cache
        self.runners = {}
        self.dims = 7
        libero = model.benchmark == "libero_plus"
        # Gripper midpoint in model space (LIBERO -1 open / +1 closed; VLABench 1 open / 0 closed).
        self.issued_midpoint = 0. if libero else .5
        self.midpoint = (self.issued_midpoint - model.gripper_offset) / model.gripper_scale
        unnormalize = model._unnormalize()
        stats = unnormalize.norm_stats["actions"]
        spread = ((np.asarray(stats.q99) - np.asarray(stats.q01) + 1e-6) / 2 if unnormalize.use_quantiles
                  else np.asarray(stats.std))
        self.euler_scale = None if libero else spread[3:6]
        # Delta actions (pi0 LIBERO): moving a sample to a new state frame shifts its clean part.
        delta = [t for t in model.draft_transforms if isinstance(t, transforms.DeltaActions) and t.mask is not None]
        mask = np.zeros(self.dims, bool)
        if delta:
            source = np.asarray(delta[0].mask, bool)[:self.dims]
            mask[:len(source)] = source
        self.delta_dims = np.flatnonzero(mask).tolist()
        normalize = next(t for t in model.draft_transforms if isinstance(t, transforms.Normalize))
        nstats = normalize.norm_stats["actions"]
        inverse = (2. / (np.asarray(nstats.q99) - np.asarray(nstats.q01) + 1e-6) if normalize.use_quantiles
                   else 1. / (np.asarray(nstats.std) + 1e-6))
        self.delta_scale = inverse[self.delta_dims] if self.delta_dims else None

    def state(self, observation):
        return np.asarray(observation["observation/state"]).copy() if self.delta_dims else None

    def rebase(self, x, old_state, new_state, t):
        """x: B x H x D samples at times t, produced under old_state(s); returns them under new_state."""
        if not self.delta_dims:
            return x
        idx = self.delta_dims
        old = np.asarray(old_state, np.float64)[..., idx]
        shift = (1. - np.asarray(t, np.float64)[..., None]) * ((old - np.asarray(new_state, np.float64)[idx]) * self.delta_scale)
        if not np.any(shift):
            return x
        if torch.is_tensor(x):
            result = x.clone()
            result[..., idx] += torch.as_tensor(np.expand_dims(shift, -2), device=x.device, dtype=x.dtype)
            return result
        result = x.copy()
        result[..., idx] += np.expand_dims(shift, -2).astype(result.dtype)
        return result

    def rti_init(self, previous, window):
        init = np.concatenate((previous[window:], np.repeat(previous[-1:], window, axis=0))).copy()
        init[:, 6] = self.midpoint + np.sign(init[:, 6] - self.midpoint) * .1   # undecided gripper
        return torch.as_tensor(init[None], device=self.model.device, dtype=torch.float32)

    @torch.inference_mode()
    def integrate(self, context, x, start, first):
        """Denoise x from `start` to 0 on the grid. Returns the chunk and the produced (t, x_t)."""
        grid = grid_from(self.grid, start)
        key = (grid, first is not None)
        if key not in self.runners:
            n = len(self.grid) - 1
            indices = [n - int(round(t * n)) for t in grid[:-1]]
            denoise = self.model.model.denoise_step

            def run(state, masks, cache, sample, cached):
                dt = torch.tensor(-1.0 / n, dtype=torch.float32, device=sample.device)
                produced = []
                for j, i in enumerate(indices):
                    t = torch.full((sample.shape[0],), 1.0 + i * (-1.0 / n), dtype=torch.float32, device=sample.device)
                    v = cached if (key[1] and j == 0) else denoise(state, masks, cache, sample, t)
                    sample = sample + dt * v
                    if i < n - 1:
                        produced.append(sample)
                return sample, tuple(produced)

            self.runners[key] = torch.compile(run, mode="max-autotune") if self.model.compiled else run
        output, produced = self.runners[key](*context, x, first if first is not None else x)
        return output.clone(), [(t, s.clone()) for t, s in zip(grid[1:-1], produced, strict=True)]

    @torch.inference_mode()
    def estimates(self, context, xs, times):
        """One batched action-head pass: clean estimates (host) and the velocities (reused if chosen)."""
        state, masks, cache = context
        b = len(times)
        t = torch.tensor(times, device=xs.device, dtype=torch.float32)
        v = self.model.stages.velocity(state.expand(b, -1), masks.expand(b, -1), self._expand(cache, b), xs, t).clone()
        estimates = xs - t[:, None, None] * v
        return estimates.float().cpu().numpy(), v

    def reference(self, output):
        return output[0].float().cpu().numpy().copy()

    def to_plan(self, inputs, output):
        return self.model.decode(inputs, output)


class XVLAOps:
    """X-VLA: the head predicts the clean chunk; x_t = t * noise + (1 - t) * clean."""

    def __init__(self, model, grid):
        self.model, self.grid = model, grid
        self.dims, self.euler_scale, self.delta_dims = 10, None, []

    def state(self, observation):
        return None

    def rebase(self, x, old_state, new_state, t):
        return x

    def rti_init(self, previous_raw, window):
        return torch.cat((previous_raw[:, window:], previous_raw[:, -1:].repeat(1, window, 1)), dim=1)

    @torch.inference_mode()
    def integrate(self, context, x, start, first):
        model, produced = self.model, []
        if start == 1 and first is None:          # the model's own sampler from noise
            noise, action = x, torch.zeros_like(x)
            for t in self.grid[:-1]:
                times = torch.full((len(noise),), t, device=noise.device)
                x = noise * times[:, None, None] + action * (1 - times[:, None, None])
                if t < 1:
                    produced.append((t, x.clone()))
                action = model.predict(context, x, times)
            return action, produced
        grid = grid_from(self.grid, start)
        for index, (t, following) in enumerate(zip(grid, grid[1:])):
            if index:
                produced.append((t, x.clone()))
            raw = first if (index == 0 and first is not None) else model.predict(
                context, x, torch.tensor([t], device=x.device, dtype=torch.float32))
            x = raw if following == 0 else raw + (following / t) * (x - raw)
        return x, produced

    @torch.inference_mode()
    def estimates(self, context, xs, times):
        raw = self.model.predict(context, xs, torch.tensor(times, device=xs.device, dtype=torch.float32))
        return self.model.post(raw).float().cpu().numpy(), raw

    def reference(self, output):
        return self.model.post(output)[0].float().cpu().numpy()

    def to_plan(self, inputs, output):
        return self.model.to_plan(self.model.post(output))


# --------------------------------------------------------------------------- policy


class RTIFalcon:
    def __init__(self, model, config: RTIFalconConfig):
        if not 1 <= config.window < model.horizon:
            raise ValueError("Need 1 <= window < horizon")
        self.model, self.config = model, config
        self.name = config.group
        ops = XVLAOps if type(model).__name__ == "XVLAModel" else PiOps
        self.ops = ops(model, config.grid)
        self.rng = np.random.default_rng(0)
        self._forced_start = None   # warm-up only
        self.reset()

    def reset(self):
        self.previous = self.previous_reference = self.previous_state = None
        self.buffer = Buffer(self.config.buffer_size, self.config.t_min)
        self.round_index = 0

    def seed(self, seed):
        self.model.seed(seed)
        self.rng = np.random.default_rng(seed)

    @property
    def metadata(self):
        return dict(method=self.name, max_execution_steps=self.config.window, horizon=self.model.horizon,
                    rti_falcon=asdict(self.config), **self.model.metadata())

    def infer(self, observation):
        cfg, model, ops = self.config, self.model, self.ops
        executed = int(observation.get("__executed_steps__", 0))
        if self.previous is not None and executed != cfg.window:
            raise ValueError("RTI-DP and Falcon execute the full window every round")
        model.begin_round()
        timer = Timer(model)
        model.sync()
        begin = time.perf_counter()
        inputs = model.prepare(observation)
        context = timer("context_ms", lambda: model.context(inputs))
        state = ops.state(observation)
        self.round_index += 1
        initial = self.previous is None
        fresh = model.noise() if initial or cfg.group == "falcon" else None
        x, start, first, kind, record = fresh, 1.0, None, "initial", {}
        if not initial and cfg.group == "rti_dp":
            previous = ops.rebase(self.previous, self.previous_state, state, 0.)
            x, start, kind = ops.rti_init(previous, cfg.window), cfg.rti_start, "rti_dp"
        elif not initial:
            def search():
                entries = list(self.buffer)
                times = [e.t for e in entries]
                xs = torch.cat([e.x for e in entries])
                if ops.delta_dims:
                    xs = ops.rebase(xs, np.stack([e.state for e in entries]), state, times)
                estimates, firsts = ops.estimates(context, xs, times)
                reference = ops.rebase(self.previous_reference, self.previous_state, state, 0.)
                d = tail_distance(estimates, reference, cfg.window, ops.dims, ops.euler_scale)
                draw = float(self.rng.random())
                index = choose(d, times, cfg.eps, draw, t_min=cfg.t_min, explore=cfg.explore)
                if self._forced_start is not None:
                    index = None if self._forced_start == 1 else next(i for i, t in enumerate(times) if t == self._forced_start)
                record.update(buffer=[dict(t=t, d=float(v)) for t, v in zip(times, d)], draw=draw)
                return index, xs, times, firsts
            index, xs, times, firsts = timer("buffer_estimate_ms", search)
            if index is None:
                kind = "falcon_noise"
            else:
                x, start, first, kind = xs[index:index + 1].clone(), times[index], firsts[index:index + 1].clone(), "falcon_reuse"
        output, produced = timer("generation_ms", lambda: ops.integrate(context, x, start, first))
        if cfg.group == "falcon":
            for t, sample in produced:
                self.buffer.add(Entry(sample, t, self.round_index, state))
        self.previous = output if type(ops) is XVLAOps else ops.reference(output)
        self.previous_reference = ops.reference(output)
        self.previous_state = state
        plan = ops.to_plan(inputs, output)
        actions = plan["control"][:cfg.window].copy()
        if cfg.binarize_gripper and type(ops) is PiOps:
            m = ops.issued_midpoint
            actions[:, 6] = np.where(actions[:, 6] > m, 1., 2. * m - 1.)
        model.sync()
        timing = dict(timer.values, total_ms=(time.perf_counter() - begin) * 1000)
        return dict(actions=actions, execution_length=len(actions), round_type=kind, start_t=start,
                    generation_steps=len(grid_from(cfg.grid, start)) - 1 - int(first is not None),
                    timing=timing, **record)

    def warmup_routes(self):
        """(buffer size, forced start) per round after the initial one."""
        cfg = self.config
        if cfg.group == "rti_dp":
            return [(None, None)] * 3
        starts = (1.0, *(t for t in cfg.grid[1:-1] if t > cfg.t_min))
        return [(b, s) for b in range(1, cfg.buffer_size + 1) for s in starts for _ in range(2)]
