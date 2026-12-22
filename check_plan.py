"""No model updates: verify split membership, stream scheduling and launch commands."""

from concurrent.futures import ThreadPoolExecutor
import hashlib, json
import numpy as np
from plan import matrix, ROOT, command, cfg, counts, manifest
from ace_training.l0_stream import Stream, quota, episode_at, GROUPS


def mock_stream(rank, world, ratio):
    stream = Stream.__new__(Stream)
    stream.rank = rank
    stream.world = world
    stream.ratio = ratio
    stream.seed = 42
    stream.prefetch_groups = 6 if world == 8 else 1
    stream._windows = {}
    stream._io = ThreadPoolExecutor(1)

    def mock(group, col):
        a = np.zeros((160, 4), dtype=np.int64)
        a[:, 0] = episode_at(group, col, ratio)
        a[:, 1] = np.arange(160)
        a[:, 2] = 160
        return a, 0, None

    stream._read = mock
    return stream


def schedule(ratio):
    nr, nh = counts(ratio)
    # Compute the 30k-step schedule, including the wraparound of the last seven groups.
    slots = np.array([[episode_at(g, c, ratio) for c in range(8)] for g in range(GROUPS)])
    disp = slots[(np.arange(GROUPS)[:, None] + np.arange(8)) % GROUPS].reshape(GROUPS, 64)
    assert np.all(np.diff(np.sort(disp, axis=1), axis=1) > 0)
    assert (np.bincount(disp.ravel(), minlength=150) * 4 * 5 == 51200).all()
    expected = (disp < nr).sum(1) * 4
    assert all(quota(i, ratio) == expected[i // 5] for i in range(30000))
    assert int(expected.sum()) * 5 == nr * 51200
    js = mock_stream(0, 1, ratio)
    shards = [mock_stream(i, 8, ratio) for i in range(8)]
    for step in [0, 4, 5, 10, 44, 65, 79, 8000, 29969, 29999]:
        for s in [js] + shards:
            s.plan(step)
        combined = np.concatenate([s._episodes for s in shards])
        assert len(combined) == 256 and all(len(s._episodes) == 32 for s in shards)
        assert np.array_equal(np.sort(js._episodes), np.sort(combined))
        assert (combined < nr).sum() == quota(step, ratio)
    for s in [js] + shards:
        s._io.shutdown()
    print(f"robot={nr}, human={nh}: exactly 51200 training windows per selected demonstration")


def check():
    runs = list(matrix())
    assert len(runs) == 64 == len({r["run"] for r in runs})
    assert len({r["archive"] for r in runs}) == 64
    assert len({(r["task"], r["model"], r["ratio"]) for r in runs}) == 64
    for r in runs:
        folder = "act_starvla_v1" if r["model"] == "act" else r["model"]
        assert r["run"].startswith(folder + "/")
        assert r["archive"] == "/".join([cfg["checkpoint_root"], folder,
                                         "L0_" + r["name"] + "_" + r["ratio"].replace(":", "_")])
        cmd, env, _ = command(r)
        assert r["gpu"] == env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
        assert r["gpus"] == 8 and 8 * r["micro_per_gpu"] * r["accumulate"] == r["global_batch"] == 256
        assert r["updates"] == 30000 and r["total_episodes"] == 150
        if r["model"] == "pi05":
            assert "ace_training.l0_pi" in cmd and "torch.distributed.run" not in cmd
        else:
            assert "torch.distributed.run" in cmd and "--nproc_per_node=8" in cmd
    for ratio in range(4):
        schedule(ratio)
    for task in cfg["tasks"]:
        robots, humans = None, set()
        indexed = {x["path"]: x for x in json.loads((ROOT / "index" / (task + ".json")).read_bytes())}
        for i in range(4):
            f = manifest(task, i)
            associated = [r for r in runs if r["manifest"] == f]
            assert len(associated) == 4 and {r["model"] for r in associated} == set(cfg["models"])
            records = json.loads((ROOT / f).read_bytes())
            nr, nh = counts(i)
            assert [r["source"] for r in records] == ["robot"] * nr + ["human"] * nh
            assert (
                len(records)
                == len({r["path"] for r in records})
                == len({r["sha256"] for r in records})
                == 150
            )
            rb = {r["path"] for r in records[:nr]}
            hu = {r["path"] for r in records[nr:]}
            assert (robots is None or rb < robots) and humans <= hu
            robots, humans = rb, hu
            assert all(
                indexed[v["path"]] == v and v["fps"] == 30 and "/L0/" in v["path"] for v in records
            )
            for model, n in [("act", 30), ("dp", 32), ("openwam_alpha", 33), ("pi05", 50)]:
                assert sum(v["longest"] >= min(n, 15) for v in records) == 150
            print(
                task,
                cfg["robot_to_human"][i],
                nr,
                nh,
                len(records),
                hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:12],
            )
        for r in indexed.values():
            with np.load(ROOT / "index" / r["arrays"]) as x:
                a, s, m = x["action"], x["state"], x["segments"]
                assert a.shape == s.shape == (r["frames"], 16)
                assert np.isfinite(a).all() and np.isfinite(s).all()
                assert (m >= 0).all() and (m <= len(a)).all() and np.all(m[:, 1] > m[:, 0])
                assert np.all(m[1:, 0] >= m[:-1, 1]) and int(np.diff(m, axis=1).max()) == r["longest"]
                if r["source"] == "human":
                    for start, stop in m:
                        if stop > start + 1:
                            assert np.array_equal(s[start + 1 : stop], a[start : stop - 1])
    print(
        "PASS: 64 eight-GPU experiments, 16 model-independent lists of 150, 30k actual global batches of 256 per plan."
    )


if __name__ == "__main__":
    check()
