import argparse
from contextlib import closing
import os
from pathlib import Path
from time import perf_counter
import tomllib

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "cache/mpl"))

import torch
import cv2
from src.action import Recognition
from src.camera import Camera
from src.display import Display
from src.pose import Pose
from src.skeleton import filter_points
from src.stgcn import load_model

TITLE = "HumanActionTest  |  ST-GCN++"


def run(seconds):
    cfg = tomllib.loads(Path("config/settings.toml").read_text(encoding="utf8"))
    rows = Path("config/actions.tsv").read_text(encoding="utf8").splitlines()
    labels = [row.split("\t") for row in rows]
    if [r[0] for r in labels] != [f"A{i}" for i in range(1, 121)]:
        raise ValueError("动作标签顺序错误")
    model = load_model(cfg["action"]["weights"])
    rec = Recognition(model, cfg, [r[1] for r in labels])
    with closing(Pose(cfg["pose"])) as pose, Camera(cfg["camera"]) as cam:
        ui = Display(cfg["display"], torch.cuda.get_device_name(), cam)
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        count = detections = 0
        start = perf_counter()
        while True:
            t, frame, fps = cam.read()
            before = perf_counter()
            raw = pose.detect(frame, t)
            pose_ms = (perf_counter()-before)*1000
            points = filter_points(raw, cfg["pose"]["confidence"])
            result = rec.update(t, points, frame.shape, raw is not None)
            out = ui.render(frame, points, rec, result, t, fps, pose_ms)
            if not count:
                width = cfg["display"]["width"]
                cv2.resizeWindow(TITLE, width, round(width*out.shape[0]/out.shape[1]))
            cv2.imshow(TITLE, out)
            count += 1
            detections += int(raw is not None)
            key = cv2.waitKey(1) & 255
            if key in (ord("d"), ord("D")):
                ui.debug = not ui.debug
            if key in (27, ord("q"), ord("Q")):
                break
            if cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if seconds and perf_counter()-start >= seconds:
                break
        print(f"frames={count} poses={detections} camera={fps:.1f} FPS "
              f"display={count/(perf_counter()-start):.1f} FPS action_ms={rec.calls_ms}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=0, help="限时启动检查，默认持续运行")
    try:
        run(parser.parse_args().seconds)
    finally:
        cv2.destroyAllWindows()
