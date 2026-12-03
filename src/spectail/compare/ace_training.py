"""Training data and frozen-policy helpers for the VLA-Rolling confidence estimator (ACE).

Ported from VLA-Rolling's ACE training (https://github.com/ZJU-OmniAI/VLA-Rolling,
scripts/finetune/libero_ace_finetune.py at commit 8fdc5d7). A training pair is an old frame i and a
new frame j = i + K of one demonstration. The frozen policy samples a chunk at frame i in N steps
from noise; its unexecuted tail (positions K..H-1) is the inherited draft and the demonstration
actions at those positions are the reference. The ACE sees the policy features of both frames and
learns upstream's ``absolute_risk_target``.

Changed from upstream: the frozen policy, its input pipeline and the ACE features are the ones used
at evaluation here (``spectail.models`` and ``compare/vla_rolling.py``), so one script covers pi0,
pi0.5 and X-VLA on LIBERO and VLABench; VLABench demonstrations and X-VLA EE6D targets for VLABench
are added.

Demonstrations:
  LIBERO     lerobot/libero (LeRobot v3: parquet + mp4 videos).
  VLABench   VLABench/vlabench_primitive_ft_lerobot (LeRobot v2: one parquet per episode); the
             paper uses the 1000 episodes in data/vlabench_ace_episodes.txt.
"""
from __future__ import annotations

from collections import OrderedDict
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch

from spectail.compare.vla_rolling_upstream.action import axis_angle_to_rotate6d, libero7_to_xvla_ee6d20


class DemoReader:
    """Frames and action windows of LeRobot demonstrations, read lazily with a small cache."""

    def __init__(self, root, bench, episodes=None):
        import pyarrow.parquet as pq
        self.root, self.bench = Path(root), bench
        self.tables, self.videos = OrderedDict(), OrderedDict()
        if bench == "libero":
            self.info = json.loads((self.root / "meta/info.json").read_text())
            self.episodes = []
            for path in sorted((self.root / "meta/episodes").rglob("*.parquet")):
                self.episodes += pq.read_table(path).to_pylist()
            rows = pq.read_table(self.root / "meta/tasks.parquet").to_pylist()
            self.tasks = {int(r["task_index"]): r.get("task", r.get("__index_level_0__")) for r in rows}
            self.files = []
            for path in sorted((self.root / "data").rglob("file-*.parquet")):
                index = pq.read_table(path, columns=["index"])["index"].to_numpy()
                self.files.append((int(index[0]), int(index[-1]) + 1, path))
        else:
            meta = self.root / "meta"
            self.info = json.loads((meta / "info.json").read_text())
            self.tasks = {int(r["task_index"]): r["task"]
                          for r in map(json.loads, (meta / "tasks.jsonl").read_text().splitlines())}
            found = {int(p.stem.split("_")[-1]): p for p in (self.root / "data").rglob("episode_*.parquet")}
            if episodes is not None:
                wanted = [line.strip() for line in Path(episodes).read_text().splitlines() if line.strip()]
                missing = [p for p in wanted if not (self.root / p).is_file()]
                if missing:
                    raise FileNotFoundError(f"{len(missing)} listed episodes are missing, e.g. {missing[0]}")
                keep = {int(Path(p).stem.split("_")[-1]) for p in wanted}
                found = {e: p for e, p in found.items() if e in keep}
            self.episodes = [{**r, "path": found[int(r["episode_index"])]}
                             for r in map(json.loads, (meta / "episodes.jsonl").read_text().splitlines())
                             if int(r["episode_index"]) in found]
        if not self.episodes:
            raise RuntimeError(f"No demonstrations under {self.root}")

    def _table(self, path):
        import pyarrow.parquet as pq
        key = str(path)
        if key not in self.tables:
            self.tables[key] = pq.read_table(key).to_pandas()
            if len(self.tables) > 4:
                self.tables.popitem(last=False)
        self.tables.move_to_end(key)
        return self.tables[key]

    def episode(self, e):
        if self.bench == "vlabench":
            return self._table(e["path"])
        import pandas as pd
        start, end = e["dataset_from_index"], e["dataset_to_index"]
        table = pd.concat([self._table(p) for a, b, p in self.files if a < end and b > start], ignore_index=True)
        return table[(table["index"] >= start) & (table["index"] < end)].sort_values("index").reset_index(drop=True)

    def sample(self, rng, H, K, count):
        """Uniform episode, uniform old frame i with i + K + H inside the episode (as upstream)."""
        valid = [e for e in self.episodes if e["length"] >= H + K]
        pairs = []
        for _ in range(count):
            e = valid[int(rng.integers(len(valid)))]
            i = int(rng.integers(0, int(e["length"]) - H - K + 1))
            pairs.append((e, i, i + K))
        return pairs

    def _video_frame(self, episode, row, key):
        import av
        prefix = "videos/" + key
        path = str(self.root / "videos" / key / f'chunk-{episode[prefix + "/chunk_index"]:03d}'
                   / f'file-{episode[prefix + "/file_index"]:03d}.mp4')
        if path not in self.videos:
            handle = av.open(path)
            handle.streams.video[0].thread_type = "AUTO"
            self.videos[path] = handle
            if len(self.videos) > 4:
                self.videos.popitem(last=False)[1].close()
        self.videos.move_to_end(path)
        handle = self.videos[path]
        stream = handle.streams.video[0]
        stamp = float(episode[prefix + "/from_timestamp"]) + float(row["timestamp"])
        handle.seek(max(0, int(stamp / float(stream.time_base))), stream=stream, backward=True)
        for frame in handle.decode(stream):
            if float(frame.time) >= stamp - .5 / self.info["fps"]:
                return frame.to_ndarray(format="rgb24")
        raise RuntimeError(f"Video frame missing: {path} {stamp}")

    def frame(self, episode, i):
        """images (policy training orientation), state and prompt of frame i."""
        from PIL import Image
        row = self.episode(episode).iloc[i]
        if self.bench == "libero":
            images = [self._video_frame(episode, row, k) for k in ("observation.images.image", "observation.images.image2")]
            state = row["observation.state"]
        else:
            images = [np.asarray(Image.open(BytesIO(row[k]["bytes"])).convert("RGB")).copy()
                      for k in ("image", "second_image", "wrist_image")]
            state = row["state"]
        return dict(images=images, state=np.asarray(state, dtype=np.float32), prompt=self.tasks[int(row["task_index"])])

    def actions(self, episode, i, H):
        """H demonstration actions from frame i (the last one repeated past the episode end)."""
        rows = self.episode(episode)
        key = "action" if self.bench == "libero" else "actions"
        actions = np.stack(rows.iloc[i:min(len(rows), i + H)][key].to_numpy()).astype(np.float32)
        return np.concatenate([actions, np.repeat(actions[-1:], max(0, H - len(actions)), axis=0)])[:H]


def vlabench7_to_xvla20(actions):
    """VLABench (xyz, Euler xyz, gripper) -> X-VLA EE6D action layout."""
    from scipy.spatial.transform import Rotation
    a = np.asarray(actions, dtype=np.float32)
    out = np.zeros((*a.shape[:-1], 20), dtype=np.float32)
    out[..., :3] = a[..., :3]
    out[..., 3:9] = Rotation.from_euler("xyz", a[..., 3:6].reshape(-1, 3)).as_matrix()[..., :2].reshape(*a.shape[:-1], 6)
    out[..., 9] = 1 - a[..., 6]
    return out


def demo_request(frame, model, bench):
    """A demonstration frame as the request the evaluation client would send for this cell."""
    images, state = frame["images"], frame["state"]
    if model == "xvla":
        if bench == "libero":
            # The X-VLA LIBERO client sends the wrist image without the 180-degree rotation.
            images = [images[0], np.ascontiguousarray(images[1][::-1, ::-1])]
            proprio = np.zeros(20, dtype=np.float32)
            proprio[:3] = state[:3]
            proprio[3:9] = axis_angle_to_rotate6d(torch.from_numpy(state[3:6])).numpy()
        else:
            # dataset cameras (front, second, wrist) -> X-VLA order (second, front, wrist)
            images = [images[1], images[0], images[2]]
            proprio = vlabench7_to_xvla20(state)
            proprio[9] = state[6]
        return {**{f"xvla/image{i}": x for i, x in enumerate(images)}, "xvla/proprio": proprio,
                "prompt": frame["prompt"]}
    from openpi_client import image_tools
    size = 256 if (model, bench) == ("pi05", "libero") else 224
    images = [image_tools.convert_to_uint8(image_tools.resize_with_pad(x, size, size)) for x in images]
    keys = (("observation/image", "observation/wrist_image") if bench == "libero" else
            ("observation/image", "observation/second_image", "observation/wrist_image"))
    return dict(zip(keys, images), **{"observation/state": state, "prompt": frame["prompt"]})


class FrozenPolicy:
    """Batched ACE features, N-step samples from noise, and model-space reference actions."""

    def __init__(self, model, features, bench):
        self.model, self.features, self.bench = model, features, bench
        self.xvla = type(model).__name__ == "XVLAModel"

    def encode(self, requests):
        inputs = [self.model.prepare(r) for r in requests]
        condition = self.features.encode_batch(requests, inputs)
        # Features may come from inference mode; clone so they can enter the ACE graph.
        condition.update({k: None if condition[k] is None else condition[k].clone()
                          for k in ("visual_embed", "visual_mask", "proprio")})
        return condition

    @torch.no_grad()
    def sample(self, condition, steps):
        model, count = self.model, len(condition["visual_embed"])
        if self.xvla:
            context = condition["context"]
            noise = torch.randn(count, model.horizon, self.features.action_dim, device=model.device)
            action = torch.zeros_like(noise)
            for i in range(steps, 0, -1):
                t = torch.full((count,), i / steps, device=model.device)
                action = model.predict(context, noise * t[:, None, None] + action * (1 - t[:, None, None]), t)
            return model.post(action).float()
        state, masks, cache = condition["context"]
        x = torch.randn(count, model.horizon, model.action_dim, device=model.device)
        for i in range(steps):
            t = torch.full((count,), 1 - i / steps, device=model.device)
            x = x - self.features.velocity(state, masks, cache, x, t) / steps
        return x[..., :self.features.action_dim]

    def reference(self, request, actions):
        """Demonstration actions in the space the policy predicts in."""
        if self.xvla:
            if self.bench == "libero":
                return libero7_to_xvla_ee6d20(torch.as_tensor(actions, device=self.model.device))
            return torch.from_numpy(vlabench7_to_xvla20(actions)).to(self.model.device)
        prepared = self.model.prepare({**request, "actions": np.asarray(actions).copy()})
        return torch.from_numpy(np.asarray(prepared["actions"])[..., :self.features.action_dim].copy()).to(self.model.device)
