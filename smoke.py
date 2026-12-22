"""Offline CPU contract test for all four L0 input pipelines, with synthetic data."""
import hashlib
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
import numpy as np
import plan
import make_splits
from ace_training import l0_stream as ls
from check_plan import schedule


def fixtures(root):
    index = root / "index"
    index.mkdir()
    records = []
    for i in range(262):
        name = f"demo_{i:03d}"
        source = "robot" if i < 150 else "human"
        state = np.zeros((53, 16), dtype=np.float32)
        state[:, [6, 14]] = 1
        state[:, 0] = np.arange(53) * 0.001 + i / 1000
        action = state.copy()
        state[1:] = action[:-1]
        np.savez(index / (name + ".npz"), state=state, action=action, segments=np.array([[1, 53]]))
        records.append(dict(source=source, path="fake/L0/" + name, fps=30, frames=53,
                            arrays=name + ".npz", longest=52, action_type="synthetic",
                            videos={k: "fake/" + k for k in ls.CAMS},
                            sha256=hashlib.sha256(action.tobytes()).hexdigest()))
    for task in plan.cfg["tasks"]:
        (index / (task + ".json")).write_text(json.dumps(records))


def rgb(url, n, lo, hi):
    assert url.startswith("fake/") and 0 <= lo < hi <= n
    t = np.arange(lo, hi, dtype=np.uint8)
    return np.broadcast_to(t[:, None, None, None], (len(t), 240, 320, 3))


def check_benchmark_commands():
    import contextlib
    import io
    import sys

    for model in ("act", "dp", "dp_transformer", "pi05", "openwam_alpha"):
        argv = ["plan.py", "--task", "toy", "--ratio", "1", "--model", model,
                "--benchmark", "--output", "unused-output"]
        with patch.object(sys, "argv", argv), patch.object(plan.subprocess, "run") as run, \
                patch.object(plan, "report"), patch.object(Path, "mkdir"), \
                patch.object(Path, "exists", return_value=False), patch.object(Path, "is_file", return_value=True), \
                contextlib.redirect_stdout(io.StringIO()):
            plan.main()
            cmd = run.call_args.args[0]
            assert cmd[cmd.index("--steps") + 1] == "30000" and "--benchmark-steps" in cmd
            if model == "act":
                assert "--standalone" in cmd
                assert cmd[cmd.index("--max-grad-norm") + 1] == "1.0"
            large = model in ("pi05", "openwam_alpha")
            assert int(cmd[cmd.index("--micro-batch") + 1]) == (8 if large else 16)
            assert int(cmd[cmd.index("--accumulate") + 1]) == (4 if large else 2)
            if not large:
                assert cmd[cmd.index("--workers") + 1] == "6"
                assert cmd[cmd.index("--input-pipeline") + 1] == "prefetch"
            with contextlib.redirect_stderr(io.StringIO()):
                argv.extend(["--accumulate", "1"])
                try:
                    plan.main()
                except SystemExit as error:
                    assert error.code == 2
                else:
                    raise AssertionError("Expected rejection of invalid global batch")
            run.assert_called_once()


def check():
    check_benchmark_commands()
    runs = list(plan.matrix())
    assert len(runs) == len({r["run"] for r in runs}) == 64
    for r in runs:
        assert r["gpus"] == 8 and r["micro_per_gpu"] * 8 * r["accumulate"] == 256
        assert r["total_episodes"] == 150 and r["updates"] == 30000
    for i in range(4):
        schedule(i)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        fixtures(root)
        with patch.object(make_splits, "ROOT", root), patch.object(ls, "BASE", root), patch.object(ls, "_frames", rgb):
            make_splits.build()
            for name, offsets in [("act", (0,)), ("dp", (0, 1)), ("pi05", (0,)),
                                  ("openwam_alpha", tuple(range(0, 33, 4)))]:
                h = plan.cfg["models"][name]
                world = 1 if name == "pi05" else 8
                size = h["micro_per_gpu"] * (8 // world)
                data = ls.Stream("dish", 3, h["horizon"], offsets=offsets, world=world)
                try:
                    batch = data.batch(0, 0, size)
                    assert batch["image"].shape == (size, len(offsets), 3, 240, 320, 3)
                    assert batch["action"].shape == (size, h["horizon"], 16)
                    assert data.episode_counts == (38, 112)
                    assert np.isfinite(batch["action"]).all() and not batch["pad"].any()
                    t = batch["image"][:, 0, 0, 0, 0, 0]
                    assert np.array_equal(batch["image"][:, :, 0, 0, 0, 0], t[:, None] + np.array(offsets))
                    # Repartition one full logical update. Check all fields, including
                    # sample order, views, action targets, domains and padding masks.
                    small = (4 if name in ("pi05", "openwam_alpha") else 16) * (8 // world)
                    for part in range(256 // (world * small * 2)):
                        double = data.batch(0, part, 2 * small)
                        for half in (0, 1):
                            single = data.batch(0, 2 * part + half, small)
                            sl = slice(half * small, (half + 1) * small)
                            for field in single:
                                assert np.array_equal(single[field], double[field][sl]), field
                    print("PASS", name, batch["image"].shape, batch["action"].shape)
                finally:
                    data._io.shutdown()
    print("PASS 64 run specifications and synthetic input contracts. No model update.")


if __name__ == "__main__":
    check()
