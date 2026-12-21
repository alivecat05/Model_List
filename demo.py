"""Write a tiny synthetic 30 Hz dataset under a new directory for porting checks."""
import argparse
import os
os.environ.pop("ACE_L0_ROOT", None)  # The generator uses the bundled template.
import json
import shutil
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
import make_splits
import smoke


def build(root):
    root.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(Path(__file__).with_name("experiment.json"), root / "experiment.json")
    smoke.fixtures(root)
    clips = root / "data"
    clips.mkdir()
    for j, camera in enumerate(smoke.ls.CAMS):
        with av.open(str(clips / (camera + ".mp4")), mode="w") as container:
            stream = container.add_stream("mpeg4", rate=30)
            stream.width, stream.height, stream.pix_fmt = 96, 72, "yuv420p"
            for t in range(53):
                rgb = np.zeros((72, 96, 3), dtype=np.uint8)
                rgb[:, :, j] = 32 + 4 * t
                rgb[:, t:t+12, :] = 255
                frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
                frame.pts = t
                for packet in stream.encode(frame):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
    for index in (root / "index").glob("*.json"):
        rows = json.loads(index.read_text())
        for r in rows:
            r["videos"] = {k: "data/" + k + ".mp4" for k in smoke.ls.CAMS}
        index.write_text(json.dumps(rows))
    with patch.object(make_splits, "ROOT", root):
        make_splits.build()
    print("Synthetic data for input checks only:", root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    build(parser.parse_args().directory.expanduser().resolve())
