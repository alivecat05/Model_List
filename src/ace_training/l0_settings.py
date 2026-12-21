import json, os
from pathlib import Path
from functools import lru_cache

ROOT = Path(os.getenv("ACE_L0_ROOT", str(Path(__file__).resolve().parents[2])))


@lru_cache(None)
def settings():
    v = json.loads((ROOT / "experiment.json").read_text())
    assert v["level"] == "L0" and v["optimizer_steps"] == 30000 and v["global_batch"] == 256
    assert v["seed"] == 42 and v["single_task"] and not v["holdout"] and v["fps"] == 30
    assert v["robot_to_human"] == ["1:0", "1:1", "1:2", "1:3"]
    assert v["views"] == ["head", "left_wrist", "right_wrist"]
    if v["global_batch"] != 256 or v["optimizer_steps"] != 30000:
        raise ValueError("Expected 30,000 optimizer updates and global batch 256")
    for name, m in v["models"].items():
        if (
            m["gpus"] != 8
            or min(m["micro_per_gpu"], m["accumulate"]) < 1
            or m["micro_per_gpu"] * m["accumulate"] != 32
        ):
            raise ValueError(f"{name}: each experiment needs 8 GPUs, 32 examples per GPU per update")
        if name in ("act", "dp") and m["accumulate"] != 1:
            raise ValueError("ACT and DP require one synchronized pass per update")
    if v["episodes_per_run"] != 150 or [
        (v["episode_counts"][k]["robot"], v["episode_counts"][k]["human"]) for k in v["robot_to_human"]
    ] != [(150, 0), (75, 75), (50, 100), (38, 112)]:
        raise ValueError("Expected four fixed 150-episode splits")
    return v


def verify_world(name, world):
    v = settings()
    m = v["models"][name]
    if world != m["gpus"] or world * m["micro_per_gpu"] * m["accumulate"] != v["global_batch"]:
        raise RuntimeError(f"{name}: expected 8 GPUs and global batch 256, got {world} GPUs")


def atomic(path, text):
    tmp = path.with_name("." + path.name + ".partial")
    tmp.write_text(text)
    tmp.replace(path)


def counts(ratio):
    v = settings()
    x = v["episode_counts"][v["robot_to_human"][int(ratio)]]
    return x["robot"], x["human"]


def manifest(task, ratio):
    r, h = counts(ratio)
    return f"splits/{task}/robot_{r:03d}_human_{h:03d}.json"
