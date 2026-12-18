from collections import deque
from threading import Condition, Thread
from time import monotonic

import cv2
from cv2_enumerate_cameras import enumerate_cameras


def open_camera(cfg):
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        try:
            devices = {d.index % 100: d.name for d in enumerate_cameras(backend)}
        except Exception as exc:
            print("设备枚举失败", exc)
            devices = {}
        print("设备列表", devices)
        indices = [cfg["index"]]
        if cfg["fallback"]:
            indices.extend(i for i in (devices or range(4)) if i not in indices)
        for index in indices:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
                cap.set(cv2.CAP_PROP_FPS, cfg["fps"])
                # DSHOW resets to YUY2 on FPS changes (5 FPS at 1080p on C920).
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                ok, frame = cap.read()
                if ok:
                    h, w = frame.shape[:2]
                    name = f"#{index} {devices.get(index, '未命名设备')} / {cap.getBackendName()}"
                    mode = f"{w} × {h}   {cap.get(cv2.CAP_PROP_FPS):g} FPS"
                    print(name, mode, flush=True)
                    return cap, name, mode
            cap.release()
    raise RuntimeError("无法读取摄像头，请检查 Windows 摄像头权限、设备占用和索引")


class Camera:
    """Only the latest decoded frame is retained. No inference backlog."""
    def __init__(self, cfg):
        self.cap, self.name, self.mode = open_camera(cfg)
        self.ready = Condition()
        self.latest = None
        self.closed = False
        self.thread = Thread(target=self.capture, daemon=True)

    def capture(self):
        times = deque(maxlen=45)
        try:
            while not self.closed:
                ok, frame = self.cap.read()
                if not ok:
                    break
                times.append(monotonic())
                fps = (len(times)-1)/(times[-1]-times[0]) if len(times) > 1 else 0
                with self.ready:
                    self.latest = times[-1], frame, fps
                    self.ready.notify()
        finally:
            self.cap.release()
            with self.ready:
                self.closed = True
                self.ready.notify_all()

    def read(self):
        with self.ready:
            self.ready.wait_for(lambda: self.latest is not None or self.closed, timeout=3)
            if self.latest is None:
                raise RuntimeError("摄像头断开或读取超时")
            result, self.latest = self.latest, None
            return result

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.closed = True
        self.thread.join(2)
