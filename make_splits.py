"""Deterministic nested, model-independent train lists. Never touches the bucket."""

import csv, hashlib, json
from plan import ROOT, cfg, counts, manifest


def build():
    flat = []
    summary = []
    for task in cfg["tasks"]:
        rows = json.loads((ROOT / "index" / (task + ".json")).read_bytes())

        # Use one order across the four ratios, so increasing the human count only adds samples.
        def order(v):
            key = hashlib.sha256(f"{cfg['seed']}/{task}/{v['path']}".encode()).hexdigest()
            return v["longest"] < 50, v["action_type"] == "next_measured", key

        robot, human = [
            sorted((v for v in rows if v["source"] == domain and v["longest"] >= 15), key=order)
            for domain in ("robot", "human")
        ]
        for i, label in enumerate(cfg["robot_to_human"]):
            r, h = counts(i)
            data = robot[:r] + human[:h]
            if (
                len(data) != 150
                or len({v["path"] for v in data}) != 150
                or len({v["sha256"] for v in data}) != 150
            ):
                raise ValueError((task, label, "need 150 distinct demonstrations"))
            dest = ROOT / manifest(task, i)
            dest.parent.mkdir(parents=True, exist_ok=True)
            content = json.dumps(data, sort_keys=True, ensure_ascii=False, indent=1) + "\n"
            dest.write_text(content)
            for v in data:
                flat.append(
                    [task, label, v["source"], v["path"], v["action_type"], v["longest"], v["sha256"]]
                )
            summary.append(
                [
                    task,
                    cfg["tasks"][task]["name"],
                    label,
                    r,
                    h,
                    len(data),
                    sum(v["action_type"] == "next_measured" for v in data),
                    *[sum(v["longest"] < m for v in data) for m in (30, 32, 50, 33)],
                    manifest(task, i),
                    hashlib.sha256(content.encode()).hexdigest(),
                ]
            )
    for file, header, body in [
        (
            "split_members.csv",
            ["task", "ratio", "source", "path", "action_type", "longest_valid_run", "action_sha256"],
            flat,
        ),
        (
            "eligibility.csv",
            [
                "task",
                "name",
                "ratio",
                "robot",
                "human",
                "total",
                "next_measured",
                "ACT_pad",
                "DP_pad",
                "PI05_pad",
                "OpenWAM_pad",
                "manifest",
                "split_sha256",
            ],
            summary,
        ),
    ]:
        with (ROOT / file).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(body)
    print("16 fixed splits, 150 distinct episodes each")


if __name__ == "__main__":
    build()
