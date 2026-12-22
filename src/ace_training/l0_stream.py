"""Time-aligned samplers shared by the four independent policy trainers."""

import hashlib, json, os, subprocess, io, time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from .l0_settings import counts, manifest
from pathlib import Path
import numpy as np

BASE = Path(os.environ.get("ACE_L0_ROOT", str(Path(__file__).resolve().parents[2])))
CAMS = ("head", "left_wrist", "right_wrist")


def _frames(remote, n, lo, hi, requested=None):
    # One camera at a time per worker. No local file and no bulk prefetch.
    import av
    from .preprocessing import letterbox_rgb

    root = os.environ.get("ACE_VIDEO_ROOT", "data").rstrip("/")
    if not root or root.startswith("-") or not remote.startswith(root + "/") or ".." in remote.split("/"):
        raise ValueError(remote)
    for attempt in range(5):
        try:
            if ":" not in root:
                path = (BASE / remote).resolve()
                if (BASE / root).resolve() not in path.parents:
                    raise ValueError("Video outside the configured root")
                buf = path.read_bytes()
            else:
                buf = subprocess.check_output(
                    [
                        os.environ.get("RCLONE", "rclone"),
                        "cat",
                        remote,
                        "--s3-no-check-bucket",
                        "--retries",
                        "1",
                        "--low-level-retries",
                        "3",
                        "--timeout",
                        "30s",
                    ],
                    timeout=100,
                    env=dict(os.environ, GOMAXPROCS="2") if requested is not None else None,
                )
            with av.open(io.BytesIO(buf)) as ctr:
                del buf
                s = ctr.streams.video[0]
                s.thread_count = 1
                if s.frames not in (0, n) or abs(float(s.average_rate) - 30) > 0.11:
                    raise ValueError((remote, n, s.frames, s.average_rate))
                start = s.start_time or 0
                if lo:
                    ctr.seek(start + int(lo / (30 * float(s.time_base))), stream=s)
                # PTS and corruption checks still cover every decoded frame.
                # Transform only frames referenced by this episode's sampled windows.
                out = {} if requested is not None else np.empty((hi - lo, 240, 320, 3), np.uint8)
                reformatter = av.video.reformatter.VideoReformatter() if requested is not None else None
                k = lo
                for f in ctr.decode(video=0):
                    pos = (f.pts - start) * float(s.time_base) * 30
                    if pos < lo - 0.5:
                        continue
                    if f.is_corrupt or abs(pos - k) > 0.25:
                        raise ValueError((remote, "PTS", pos, k))
                    if requested is None or k in requested:
                        out[k - lo] = letterbox_rgb(f, (240, 320), reformatter)
                    k += 1
                    if k == hi:
                        return out
                raise ValueError((remote, k, hi))
        except Exception as exc:
            print("retry", str(exc)[:300], flush=True)
            if attempt == 4:
                raise
            time.sleep(1 + attempt)


# 30,000 updates / 5 updates per rolling group. Each group participates 8 times.
GROUPS = 6000


@lru_cache(maxsize=16)
def episode_order(ratio, seed=42):
    nr, nh = counts(ratio)
    rng = np.random.default_rng([seed, 3123])
    # Interleave the two source pools according to their actual integer counts.
    r = iter(rng.permutation(nr))
    h = iter(nr + rng.permutation(nh))
    return tuple(int(next(r) if (i + 1) * nr // 150 != i * nr // 150 else next(h)) for i in range(150))


@lru_cache(maxsize=GROUPS)
def columns(group):
    return np.random.default_rng([group, 422]).permutation(8)


def episode_at(group, col, ratio, seed=42):
    return episode_order(ratio, seed)[(group * 8 + int(columns(group)[col])) % 150]


def quota(step, ratio):
    # Sum over all selected episodes. Quotas are derived from the fixed lists.
    nr, _ = counts(ratio)
    start = (step // 5) * 8
    return 4 * ((start + 64) * nr // 150 - start * nr // 150)


class Stream:
    def __init__(
        self,
        task,
        ratio,
        horizon,
        offsets=(0,),
        cameras=CAMS,
        rank=0,
        world=1,
        seed=42,
        prefetch_groups=1,
        parallel_views=False,
        decode_workers=6,
    ):
        self.task = task
        self.ratio = int(ratio)
        self.rank = rank
        self.world = world
        self.seed = seed
        if not 1 <= prefetch_groups <= 8:
            raise ValueError("Prefetch must be between 1 and 8 groups")
        self.prefetch_groups = prefetch_groups
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.horizon = horizon
        self.cam = tuple(cameras)
        need = max(horizon, max(offsets) + 1)
        assert min(offsets) >= 0 and self.ratio in range(4) and 0 <= rank < world and 256 % world == 0
        if world not in (1, 8):
            raise ValueError("Expected 8 DDP workers or one JAX controller")
        raw = (BASE / manifest(task, self.ratio)).read_bytes()
        rows = json.loads(raw)
        nr, nh = counts(self.ratio)
        if (
            [r["source"] for r in rows] != ["robot"] * nr + ["human"] * nh
            or len({r["path"] for r in rows}) != 150
            or len({r["sha256"] for r in rows}) != 150
        ):
            raise ValueError("Expected 150 distinct, source-ordered demonstrations")
        self.episode_counts = (nr, nh)
        self.digest = hashlib.sha256(raw).hexdigest()
        if not 1 <= decode_workers <= 12:
            raise ValueError("decode_workers must be 1..12 per process")
        self._io = ThreadPoolExecutor(max_workers=4)
        # Keep camera jobs separate from coordinators waiting on their futures.
        self._views = ThreadPoolExecutor(max_workers=decode_workers) if parallel_views else None
        self._windows = {}
        self._lengths = []
        self.videos = []
        self.ids = []
        srows = []
        arows = []
        pools = [[], []]
        valid_ranges = [[], []]
        offset = 0
        for row in rows:
            source = ("robot", "human").index(row["source"])
            assert row["fps"] == 30
            with np.load(BASE / "index" / row["arrays"]) as z:
                state, action, segments = z["state"], z["action"], z["segments"]
            n = len(action)
            assert state.shape == action.shape == (n, 16)
            maps = tuple(row["videos"][k] for k in cameras)
            episode = len(self.videos)
            used = False
            for i, j in segments:
                i, j = int(i), int(j)
                assert 0 <= i < j <= n
                if j - i < min(need, int(row["longest"])):
                    continue
                # Only fall back to the longest valid run when the whole clip lacks a full window.
                k = max(1, j - i - need + 1)
                pools[source].append(
                    np.column_stack(
                        (np.full(k, episode), np.arange(i, i + k), np.full(k, j), np.full(k, offset))
                    )
                )
                valid_ranges[source].append(np.arange(i + offset, j + offset))
                used = True
            if used:
                self.videos.append(maps)
                self.ids.append(row["path"])
                self._lengths.append(n)
                srows.append(state)
                arows.append(action)
                offset += n
        if len(self.ids) != 150:
            raise ValueError("A selected episode could not be used")
        self.s = np.concatenate(srows).astype("float32")
        self.a = np.concatenate(arows).astype("float32")
        self.pools = [np.vstack(ps).astype(np.int64) for ps in pools if ps]
        assert len(self.pools) == (2 if self.ratio else 1)
        by_source = [np.concatenate(x) for x in valid_ranges if x]
        self.valid = np.concatenate(by_source)
        self.stats = {}
        for name, arr in [("state", self.s), ("action", self.a)]:
            pop = [arr[x] for x in by_source]
            # Weighted mean/variance, extrema and empirical weighted quantiles for model-specific normalization.
            weights = [nr / 150, nh / 150]
            mean = sum(w * v.mean(axis=0, dtype=np.float64) for v, w in zip(pop, weights))
            var = sum(w * np.square(v - mean).mean(axis=0) for v, w in zip(pop, weights))
            raw = np.concatenate(pop)
            assert np.isfinite(raw).all()

            def put(k, v):
                self.stats[name + "_" + k] = np.asarray(v, dtype=np.float32)

            put("mean", mean)
            put("std", np.maximum(np.sqrt(var), 0.01))
            put("min", raw.min(0))
            put("max", raw.max(0))
            w = np.concatenate([np.full(len(v), p / len(v)) for v, p in zip(pop, weights)])
            quant = []
            for v in raw.T:
                ix = np.argsort(v)
                quant.append(v[ix[np.searchsorted(w[ix].cumsum(), [0.01, 0.99])]])
            put("q01", np.array(quant)[:, 0])
            put("q99", np.array(quant)[:, 1])
        self._step = None
        self._groups = []
        for pool in self.pools:
            self._groups.extend(np.split(pool, np.flatnonzero(np.diff(pool[:, 0])) + 1))

    def close(self):
        self._io.shutdown(wait=True, cancel_futures=True)
        if self._views is not None:
            self._views.shutdown(wait=True, cancel_futures=True)

    def _read(self, group, col):
        # A slot owns 160 examples from one demonstration. No cross-record padding.
        episode = episode_at(group, col, self.ratio, self.seed)
        g = self._groups[episode]
        rng = np.random.default_rng([self.seed, group, col, 9821])
        anchor = int(rng.choice(g[:, 1]))
        lo = max(0, min(anchor - 96, self._lengths[episode] - 192))
        choices = g[(g[:, 1] >= lo) & (g[:, 1] < lo + 192)]
        hi = int(np.minimum(choices[:, 1] + max(self.offsets) + 1, choices[:, 2]).max())
        lo = int(choices[0, 1])
        chosen = choices[rng.choice(len(choices), size=160, replace=len(choices) < 160)]
        if self._views is None:
            views = tuple(_frames(u, self._lengths[episode], lo, hi) for u in self.videos[episode])
        else:
            # Same episode choice, RNG and padding as the serial implementation.
            ids = np.minimum(chosen[:, 1, None] + self.offsets, chosen[:, 2, None] - 1)
            needed = frozenset(ids.ravel().tolist())
            futures = [self._views.submit(_frames, u, self._lengths[episode], min(needed),
                                          max(needed) + 1, needed) for u in self.videos[episode]]
            lo = min(needed)
            views = tuple(f.result() for f in futures)
        return chosen, lo, views

    def plan(self, step):
        # A new group of eight episodes enters the rolling window every five updates.
        # All eight GPUs together draw 4 windows per active episode (64 x 4 = 256).
        if not 0 <= step < 30000:
            raise ValueError(step)
        first = step // 5
        active = [(first + i) % GROUPS for i in range(8)]
        # Only overlap bucket reads and decoding. Sampling still uses the eight active groups.
        future = [(first + i) % GROUPS for i in range(8, 8 + min(self.prefetch_groups, GROUPS - 1 - first))]
        keep = active + future
        self._windows = {k: v for k, v in self._windows.items() if k[0] in keep}
        for g in keep:
            for col in range(self.rank, 8, self.world):
                if (g, col) not in self._windows:
                    self._windows[g, col] = self._io.submit(self._read, g, col)
        self._buffers = []
        parts = []
        ids = []
        for i, g in enumerate(active):
            start = ((7 - i) * 5 + step % 5) * 4
            for col in range(self.rank, 8, self.world):
                block, lo, views = self._windows[g, col].result()
                chosen = block[start : start + 4].copy()
                ids.extend(chosen[:, 0])
                chosen[:, 0] = len(self._buffers)
                self._buffers.append((lo, views))
                parts.append(chosen)
        rng = np.random.default_rng([self.seed, self.rank, int(step), 323])
        order = rng.permutation(256 // self.world)
        self._plan = np.vstack(parts)[order]
        self._episodes = np.array(ids, dtype=np.int64)[order]
        self._domain = (self._episodes >= counts(self.ratio)[0]).astype(np.int64)
        self._step = step

    def batch(self, step, micro, size, *, image_out=None):
        if step != self._step:
            self.plan(step)
        sl = slice(micro * size, (micro + 1) * size)
        x = self._plan[sl]
        assert len(x) == size and 256 % (size * self.world) == 0
        epi, idx, stop, base = x.T
        shape = (size, len(self.offsets), len(self.cam), 240, 320, 3)
        im = np.empty(shape, np.uint8) if image_out is None else image_out
        if im.shape != shape or im.dtype != np.uint8:
            raise ValueError("Invalid image staging buffer")
        raw_frame = idx[:, None] + self.offsets
        frame = np.minimum(raw_frame, stop[:, None] - 1)
        target = idx[:, None] + np.arange(self.horizon)
        for j, e in enumerate(epi):
            lo, views = self._buffers[e]
            for c, mp in enumerate(views):
                for k, fr in enumerate(frame[j]):
                    im[j, k, c] = mp[fr - lo]
        return dict(
            image=im,
            state=self.s[base + idx],
            states=self.s[base[:, None] + frame],
            action=self.a[base[:, None] + np.minimum(target, stop[:, None] - 1)],
            pad=target >= stop[:, None],
            domain=self._domain[sl],
            episode=self._episodes[sl],
            video_valid=raw_frame < stop[:, None],
        )
