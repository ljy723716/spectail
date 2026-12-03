"""Offline calibration of the per-action thresholds T_k = phi * Rc_k.

Input: rounds recorded by the full-generation baseline with N_c steps (``--record``). A round is
used when the previous chunk left at least h actions. For each used round (one shared context):

1. Draw K chunks with N steps (the baseline's step count). Cluster their first h actions
   (average linkage on per-action RMS distance; best silhouette among 2/3/4 classes; kept only when
   silhouette >= 0.5 and every class has >= 4 members, else one class). The class radius of
   action k is the largest distance between two members of a class at that action.
2. Feasible actions. A draft action is feasible when the draft's prefix up to it stays within
   the radius of its nearest class (k < L_old), or when refining the draft from some t <= 0.5
   with that prefix frozen keeps it within the radius for at least 3 of 4 noises (k < L_ref(t)).
3. Probe. The draft is noised at t_v (4 noises) and one action-head pass gives the estimate;
   c_k = change of action k between estimate and draft (the verifier's metric).

Rc_k = median over rounds of the radius of the draft's class; phi = 95% quantile of c_k / Rc_k
over feasible actions; T_k = phi * Rc_k.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

SAMPLES, REPEATS, MAX_ROUNDS = 32, 4, 800
REFINE_TIMES = (0.1, 0.2, 0.3, 0.4, 0.5)
QUANTILE = 0.95


# --------------------------------------------------------------------------- model operations


class PiCalibration:
    """pi0 / pi0.5 in normalized model space; distance = RMS over xyz + rotation (dims 0..5)."""

    def __init__(self, model, window):
        from spectail.models.openpi import expand_kv_cache, generate_chunk
        self.model, self.window = model, window
        self._expand, self._generate = expand_kv_cache, generate_chunk
        stats = model._unnormalize()
        s = stats.norm_stats["actions"]
        spread = ((np.asarray(s.q99) - np.asarray(s.q01) + 1e-6) / 2 if stats.use_quantiles else np.asarray(s.std))
        self.euler_scale = spread[3:6] if model.benchmark == "vlabench" else None

    def metric(self):
        if self.euler_scale is None:
            return {}
        return dict(euler_wrap_scale=self.euler_scale.tolist(), old_open_threshold=.1)

    def distance(self, a, b):
        d = np.asarray(a)[..., :self.window, :6].astype(np.float64) - np.asarray(b)[..., :self.window, :6].astype(np.float64)
        if self.euler_scale is not None:
            d[..., 3:6] = (np.pi - np.remainder(np.pi - d[..., 3:6] * self.euler_scale, 2 * np.pi)) / self.euler_scale
        return np.sqrt(np.mean(d ** 2, axis=-1))

    def context(self, observation, count):
        state, masks, cache = self.model.context(self.model.prepare(observation))
        return state.expand(count, -1), masks.expand(count, -1), self._expand(cache, count)

    def noise(self, count, generator):
        m = self.model
        return torch.randn((count, m.horizon, m.action_dim), generator=generator, device=m.device, dtype=torch.float32)

    @torch.inference_mode()
    def samples(self, context, noise, steps):
        return self._generate(self.model.model, *context, noise, steps).float().cpu().numpy()

    @torch.inference_mode()
    def probe(self, context, draft, noise, t):
        noisy = t * noise + (1 - t) * draft
        v = self.model.model.denoise_step(*context, noisy, torch.full((len(noise),), t, device=noise.device))
        return (noisy - t * v).float().cpu().numpy()

    @torch.inference_mode()
    def frozen_refine(self, context, draft, noise, start, accepted):
        schedule = tuple(round(start - 0.1 * i, 10) for i in range(int(round(start * 10)) + 1))
        x = (1 - schedule[0]) * draft + schedule[0] * noise
        for current, following in zip(schedule, schedule[1:]):
            v = self.model.model.denoise_step(*context, x, torch.full((len(x),), current, device=x.device))
            x = x + (following - current) * v
            if accepted:
                x[:, :accepted] = (1 - following) * draft[:, :accepted] + following * noise[:, :accepted]
        return x.float().cpu().numpy()


class XVLACalibration:
    """X-VLA in post-processed action space; distance = RMS over xyz + 6-D rotation (dims 0..8),
    each dim divided by its population std over all recorded chunks (``distance_scale``)."""

    def __init__(self, model, window, scale):
        self.model, self.window, self.scale = model, window, np.asarray(scale, np.float64)

    def metric(self):
        return dict(distance_scale=self.scale.tolist())

    def distance(self, a, b):
        d = (np.asarray(a)[..., :self.window, :9].astype(np.float64) - np.asarray(b)[..., :self.window, :9]) / self.scale
        return np.sqrt(np.mean(d ** 2, axis=-1))

    def context(self, observation, count):
        m = self.model
        return m.context(m.prepare(observation))

    def noise(self, count, generator):
        m = self.model
        return torch.randn(count, m.horizon, 20, device=m.device, dtype=torch.float32, generator=generator)

    @torch.inference_mode()
    def samples(self, context, noise, steps):
        m, action = self.model, torch.zeros_like(noise)
        for i in range(steps, 0, -1):
            t = torch.full((len(noise),), i / steps, device=noise.device)
            action = m.predict(context, noise * t[:, None, None] + action * (1 - t[:, None, None]), t)
        return m.post(action).float().cpu().numpy()

    @torch.inference_mode()
    def probe(self, context, draft, noise, t):
        m = self.model
        times = torch.full((len(noise),), t, device=noise.device)
        return m.post(m.predict(context, t * noise + (1 - t) * draft, times)).float().cpu().numpy()

    @torch.inference_mode()
    def frozen_refine(self, context, draft, noise, start, accepted):
        m = self.model
        action = draft.expand(len(noise), -1, -1).clone()
        for remaining in range(int(round(start * 10)), 0, -1):
            current = remaining / 10
            times = torch.full((len(noise),), current, device=noise.device)
            action = m.predict(context, current * noise + (1 - current) * action, times)
            if accepted:
                action[:, :accepted] = draft[:, :accepted]
        end = m.post(action)
        if accepted:
            end[:, :accepted] = draft[:, :accepted]
        return end.float().cpu().numpy()


def xvla_scale(plans):
    """Population std (float64) of dims 0..8 over every action of every recorded chunk."""
    values = np.concatenate([np.asarray(p)[:, :9].astype(np.float64) for p in plans])
    scale = values.std(axis=0)
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Distance scales must be finite and positive")
    return scale


# --------------------------------------------------------------------------- clustering and labels


def cluster(samples, ops):
    from scipy.cluster.hierarchy import cut_tree, linkage
    from scipy.spatial.distance import squareform
    per_step = ops.distance(samples[:, None], samples[None])            # K x K x h
    rms = np.sqrt(np.mean(per_step ** 2, axis=-1))
    tree = linkage(squareform(rms, checks=False), method="average")
    best = None
    for k in (2, 3, 4):
        labels = cut_tree(tree, n_clusters=k).ravel()
        sizes = np.bincount(labels, minlength=k)
        scores = []
        for i, label in enumerate(labels):
            if sizes[label] == 1:
                scores.append(0.)
                continue
            within = rms[i, labels == label].sum() / (sizes[label] - 1)
            between = min(rms[i, labels == other].mean() for other in range(k) if other != label)
            scores.append(float((between - within) / max(within, between)) if max(within, between) else 0.)
        score = float(np.mean(scores))
        if best is None or score > best[0]:
            best = (score, labels, sizes)
    score, labels, sizes = best
    if not (score >= .5 and min(sizes) >= 4):
        labels = np.zeros(len(samples), dtype=np.int64)
    return labels, per_step


def class_radii(per_step, labels, statistic):
    radii = []
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        pairs = per_step[members[:, None], members[None]][np.triu_indices(len(members), 1)]
        radii.append(np.median(pairs, axis=0) if statistic == "median" else pairs.max(axis=0))
    return np.stack(radii)


def nearest_by_class(blocks, samples, labels, ops):
    d = ops.distance(np.asarray(blocks)[..., None, :, :], samples)       # ... x K x h
    return np.stack([d[..., labels == c, :].min(axis=-2) for c in np.unique(labels)], axis=-2)


def passing_length(near, radii):
    """Longest prefix within the radius over classes (and that class)."""
    lengths = np.logical_and.accumulate(near <= radii, axis=-1).sum(axis=-1)
    return lengths.max(axis=-1), lengths.argmax(axis=-1)


def process_round(ops, observation, draft, t_v, steps, seed):
    window = ops.window
    context = ops.context(observation, SAMPLES)
    generator = torch.Generator(device=ops.model.device).manual_seed(seed)
    samples = ops.samples(context, ops.noise(SAMPLES, generator), steps)
    labels, per_step = cluster(samples, ops)
    median_radii, max_radii = class_radii(per_step, labels, "median"), class_radii(per_step, labels, "max")
    old_near = nearest_by_class(draft, samples, labels, ops)
    frozen_prefix = int(passing_length(old_near, median_radii)[0])
    old_length, old_class = (int(x) for x in passing_length(old_near, max_radii))
    small = ops.context(observation, REPEATS) if SAMPLES != REPEATS else context
    tensor = torch.as_tensor(draft, device=ops.model.device)[None]
    refined = []
    for start in REFINE_TIMES:
        ends = ops.frozen_refine(small, tensor, ops.noise(REPEATS, generator), start, frozen_prefix)
        lengths = passing_length(nearest_by_class(ends, samples, labels, ops), max_radii)[0]
        refined.append(np.sort(lengths)[-3])   # reached by at least 3 of 4 noises
    feasible = np.array([k < old_length or any(k < r for r in refined) for k in range(window)])
    estimate = ops.probe(small, tensor, ops.noise(REPEATS, generator), t_v)
    change = ops.distance(estimate, draft[None])                       # REPEATS x h
    return dict(feasible=feasible, radius=max_radii[old_class], change=change, labels=labels,
                old_length=old_length, refined_lengths=np.asarray(refined))


def timestep_round(ops, observation, draft, steps, seed, times=tuple(i / 10 for i in range(1, 11))):
    """Data for choosing t_v and t_r (one round; see scripts/select_timesteps.py).

    Labels every draft action as reusable / refinable / discard (step 2 above), then for each t
    computes the one-step estimate of the draft noised at t (REPEATS noises).
    """
    context = ops.context(observation, SAMPLES)
    generator = torch.Generator(device=ops.model.device).manual_seed(seed)
    samples = ops.samples(context, ops.noise(SAMPLES, generator), steps)
    labels, per_step = cluster(samples, ops)
    median_radii, max_radii = class_radii(per_step, labels, "median"), class_radii(per_step, labels, "max")
    old_near = nearest_by_class(draft, samples, labels, ops)
    frozen_prefix = int(passing_length(old_near, median_radii)[0])
    old_length, old_class = (int(x) for x in passing_length(old_near, max_radii))
    small = ops.context(observation, REPEATS) if SAMPLES != REPEATS else context
    tensor = torch.as_tensor(draft, device=ops.model.device)[None]
    refined = []
    for start in REFINE_TIMES:
        ends = ops.frozen_refine(small, tensor, ops.noise(REPEATS, generator), start, frozen_prefix)
        refined.append(np.sort(passing_length(nearest_by_class(ends, samples, labels, ops), max_radii)[0])[-3])
    label = np.array(["reusable" if k < old_length else "refinable" if any(k < r for r in refined) else "discard"
                      for k in range(ops.window)])
    change, back, same_route = [], [], []
    for t in times:
        estimate = ops.probe(small, tensor, ops.noise(REPEATS, generator), t)
        change.append(ops.distance(estimate, draft[None]))                               # REPEATS x h
        near = nearest_by_class(estimate, samples, labels, ops)                          # REPEATS x C x h
        back.append(near[:, old_class] <= max_radii[old_class])                          # within the draft's class
        same_route.append(passing_length(near, max_radii)[1] == old_class)
    multimodal = len(np.unique(labels)) > 1
    minority = multimodal and np.sum(labels == old_class) < len(labels) / 2
    return dict(label=label, radius=max_radii[old_class], change=np.stack(change), back=np.stack(back),
                same_route=np.stack(same_route), multimodal=multimodal, minority=bool(minority))


def timestep_tables(rows, times=tuple(i / 10 for i in range(1, 11)), false_discard=0.05):
    """Per t: t_v columns (catch rate at 5% wrongly discarded usable actions, AUC) and t_r columns."""
    label = np.stack([r["label"] for r in rows])                      # rounds x h
    rc = np.median(np.stack([r["radius"] for r in rows]), axis=0)
    usable, discard = label != "discard", label == "discard"
    deviated = label == "refinable"
    table = []
    for i, t in enumerate(times):
        ratio = np.stack([r["change"][i] for r in rows]) / rc       # rounds x REPEATS x h
        good = ratio[np.broadcast_to(usable[:, None], ratio.shape)]
        bad = ratio[np.broadcast_to(discard[:, None], ratio.shape)]
        cut = np.quantile(good, 1 - false_discard) if len(good) else np.nan
        auc = float(np.mean(bad[:, None] > good[None])) if len(good) and len(bad) else np.nan
        back = np.stack([r["back"][i] for r in rows])                # rounds x REPEATS x h
        route = np.array([r["same_route"][i].mean() for r in rows])
        minority = np.array([r["minority"] for r in rows])
        multimodal = np.array([r["multimodal"] for r in rows])
        table.append(dict(
            t=t,
            catch_rate=float(np.mean(bad > cut)) if len(bad) else np.nan, auc=auc,
            deviated_brought_back=float(back[np.broadcast_to(deviated[:, None], back.shape)].mean()) if deviated.any() else np.nan,
            route_kept_multimodal=float(route[multimodal].mean()) if multimodal.any() else np.nan,
            route_kept_minority=float(route[minority].mean()) if minority.any() else np.nan))
    counts = dict(rounds=len(rows), usable=int(usable.sum()), discard=int(discard.sum()), deviated=int(deviated.sum()),
                  multimodal_rounds=int(sum(r["multimodal"] for r in rows)),
                  minority_rounds=int(sum(r["minority"] for r in rows)))
    return table, counts


def thresholds(rows):
    feasible = np.stack([r["feasible"] for r in rows])
    radius = np.stack([r["radius"] for r in rows])
    change = np.stack([r["change"] for r in rows])                     # rounds x REPEATS x h
    rc = np.median(radius, axis=0)
    if not np.isfinite(rc).all() or np.any(rc <= 0) or not feasible.any():
        raise ValueError("No feasible actions or invalid class radii")
    ratio = change / rc[None, None]
    phi = float(np.quantile(ratio[np.broadcast_to(feasible[:, None], ratio.shape)], QUANTILE))
    return dict(phi=phi, Rc=rc.tolist(), threshold=(phi * rc).tolist(), rounds=len(rows),
                feasible_actions=int(feasible.sum()))


def load_rounds(directory, window):
    """Recorded rounds whose draft has at least `window` real actions; at most MAX_ROUNDS, evenly spaced."""
    paths = sorted(Path(directory).glob("round_*.npz"))
    plans, usable = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            plans.append(data["plan_model"])
            if int(data["valid"]) >= window:
                usable.append(path)
    if len(usable) > MAX_ROUNDS:
        usable = [usable[i] for i in np.linspace(0, len(usable) - 1, MAX_ROUNDS, dtype=int)]
    return usable, plans


def read_round(path):
    with np.load(path, allow_pickle=False) as data:
        observation = {k[4:]: (str(data[k]) if data[k].dtype.kind == "U" else data[k].copy())
                       for k in data.files if k.startswith("obs/")}
        return observation, data["draft"].copy()
