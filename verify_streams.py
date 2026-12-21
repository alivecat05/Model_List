"""Check every training dataset through its actual constructor, using dummy RGB in place of network reads."""

from plan import matrix
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from ace_training import l0_stream as ls


def verify(row):
    model = row["model"]
    horizon, offsets = {
        "act": (30, (0,)),
        "dp": (32, (0, 1)),
        "pi05": (50, (0,)),
        "openwam_alpha": (32, tuple(range(0, 33, 4))),
    }[model]
    i = int(row["ratio"][-1])
    x = ls.Stream(
        row["task"], i, horizon, offsets=offsets, world=1 if model == "pi05" else 8
    )
    assert len(x._groups) == len(x.ids) == len(set(x.ids)) == 150
    assert x.episode_counts == (row["robot_episodes"], row["human_episodes"])
    assert all(np.isfinite(v).all() for v in x.stats.values())
    ls._frames = lambda url, n, lo, hi: np.arange(lo, hi)
    seen = set()
    pads = 0
    checked = set()
    for j in range(19 * 8):
        block, lo, cams = x._read(j // 8, j % 8)
        e = int(block[0, 0])
        seen.add(e)
        assert np.all(block[:, 0] == e)
        frame = np.minimum(
            block[:, 1, None] + np.asarray(offsets), block[:, 2, None] - 1
        )
        assert frame.min() >= lo and frame.max() - lo < len(cams[0])
        if e in checked:
            continue
        checked.add(e)
        pads += int(
            bool(np.any(block[:, 1] + max(horizon, max(offsets) + 1) > block[:, 2]))
        )
        assert np.all(block[:, 2] <= x._lengths[e])
    assert len(seen) == 150
    x._io.shutdown()
    return row["run"], len(seen), pads, x.digest


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        for record in pool.map(verify, matrix()):
            print(json.dumps(record), flush=True)
