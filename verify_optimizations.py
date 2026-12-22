"""Compare selected RGB pixels or two complete benchmark logs. No checkpoints needed."""

import argparse
import json
import math
from pathlib import Path


def frames(task, ratio, workers):
    import numpy as np
    import plan  # use the same local source path as the training entry point
    from ace_training.l0_stream import Stream, episode_at

    options = dict(task=task, ratio=ratio, horizon=32, offsets=(0, 1), rank=0, world=8)
    ref = Stream(**options)
    fast = Stream(**options, parallel_views=True, decode_workers=workers)
    try:
        # One sampled episode for each domain, all 160 windows in its block.
        todo = {0, 1} if ratio else {0}
        checked = 0
        for col in range(8):
            domain = int(episode_at(0, col, ratio) >= plan.counts(ratio)[0])
            if domain not in todo:
                continue
            a, lo, old = ref._read(0, col)
            b, start, new = fast._read(0, col)
            np.testing.assert_array_equal(a, b)
            ids = np.unique(np.minimum(a[:, 1, None] + ref.offsets, a[:, 2, None] - 1))
            if not len(ids) or len(old) != len(new) or len(old) != 3:
                raise AssertionError("Missing frames or views")
            for x, y in zip(old, new):
                for idx in ids:
                    np.testing.assert_array_equal(x[idx - lo], y[idx - start])
                    checked += 1
            todo.remove(domain)
            if not todo:
                break
        if todo:
            raise AssertionError("Not all requested sources were tested")
        print(json.dumps(dict(equal_rgb_frames=checked, samples=160 * (2 if ratio else 1))))
    finally:
        ref.close()
        fast.close()


def compare(left, right):
    def read(folder, name):
        return json.loads((folder / name).read_text())

    if left.resolve() == right.resolve():
        raise ValueError("Select two different runs")
    a, b = (read(folder, "benchmark.json") for folder in (left, right))
    for k in ("devices", "global_batch", "micro_per_gpu", "accumulate", "warmup", "steps"):
        if a[k] != b[k]:
            raise ValueError("Different benchmark settings for " + k)
    if a["devices"] != 8 or a["global_batch"] != 256 or a["micro_per_gpu"] * a["accumulate"] != 32:
        raise ValueError("Expected 8 devices and global batch 256")
    specs = [read(folder, "run.json") for folder in (left, right)]
    for spec in specs:
        if "config" in spec:
            spec["config"].pop("use_gradient_checkpointing", None)
    if specs[0] != specs[1]:
        raise ValueError("Different run specs or split digests")
    logs = [[json.loads(x) for x in (folder / "metrics.jsonl").read_text().splitlines()]
            for folder in (left, right)]
    n = a["warmup"] + a["steps"]
    if not all(len(log) == n for log in logs):
        raise ValueError("Incomplete metrics")
    keys = ("loss", "grad_norm", "action", "video", "lr", "robot", "human")
    maximum = {}
    for step, (x, y) in enumerate(zip(*logs), 1):
        if x["step"] != step or y["step"] != step:
            raise ValueError("Out-of-order steps")
        for k in keys:
            if k != "loss" and k not in x and k not in y:
                continue
            if not math.isfinite(x[k]) or not math.isfinite(y[k]):
                raise ValueError("Nonfinite " + k)
            maximum[k] = max(maximum.get(k, 0), abs(x[k] - y[k]))
    result = dict(updates=n, max_abs_delta=maximum)
    if "robot" in maximum:
        old, new = (read(folder, "first_update.json") for folder in (left, right))
        required = {"inputs_by_rank", "initial", "updated", "gradients"}
        if specs[0].get("model") == "dp":
            required.add("ema")
        if not required.issubset(old) or len(old["inputs_by_rank"]) != 8:
            raise ValueError("Incomplete first-update audit")
        result["exact_first_update"] = {key: old.get(key) == new.get(key) for key in old.keys() | new.keys()}
    print(json.dumps(result, indent=2, sort_keys=True))
    if any(maximum.values()) or not all(result.get("exact_first_update", {}).values()):
        raise SystemExit("Recorded metrics or digests differ. Investigate before changing the training default.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    check = commands.add_parser("frames", help="serial vs parallel decoding, robot and human where available")
    check.add_argument("--task", default="toy")
    check.add_argument("--ratio", type=int, choices=range(4), default=1)
    check.add_argument("--workers", type=int, default=6)
    diff = commands.add_parser("compare", help="strict equality, ACT/DP require --audit-update")
    diff.add_argument("left", type=Path)
    diff.add_argument("right", type=Path)
    args = parser.parse_args()
    if args.mode == "frames":
        frames(args.task, args.ratio, args.workers)
    else:
        compare(args.left, args.right)
