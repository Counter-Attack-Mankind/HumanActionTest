import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .pose import CONNECTIONS
from .skeleton import COCO

INK = "#eaf1fa"
MUTED = "#9eb1c7"
ACCENT = "#59e4bc"


def draw_skeleton(frame, points):
    h, w = frame.shape[:2]
    xy = np.rint(points[:, :2] * (w-1, h-1)).astype(int)
    mask = points[:, 2] > 0
    if mask.sum() < 2:
        return
    lo, hi = xy[mask].min(0)-12, xy[mask].max(0)+12
    cv2.rectangle(frame, lo, hi, (186, 224, 84), 1, cv2.LINE_AA)
    for a, b in CONNECTIONS:
        if mask[a] and mask[b]:
            cv2.line(frame, xy[a], xy[b], (189, 238, 58), 2, cv2.LINE_AA)
    for p in xy[mask]:
        cv2.circle(frame, p, 4, (37, 44, 46), -1, cv2.LINE_AA)
        cv2.circle(frame, p, 3, (48, 195, 255), -1, cv2.LINE_AA)


class Display:
    def __init__(self, cfg, device, camera):
        self.fonts = {s: ImageFont.truetype(cfg["font"], s) for s in (15, 17, 20, 28)}
        self.device = device
        self.camera = camera

    def render(self, frame, points, rec, result, t, fps, pose_ms):
        action, pose, scores, level = result
        panel = Image.new("RGB", (420, 720), "#111c2c")
        d = ImageDraw.Draw(panel)

        def put(x, y, value, size=17, color=INK, right=False):
            d.text((x, y), str(value), fill=color, font=self.fonts[size],
                   anchor="rm" if right else "lm")

        def line(y):
            d.line((24, y, 396, y), "#304357")

        count = np.count_nonzero(points[:, 2])
        status = action if action in ("未检测到人体", "有效骨架不足") else "已检测"
        put(24, 26, "人体检测   " + status, 17, ACCENT if status == "已检测" else MUTED)
        put(396, 26, f"有效点  {count} / 33", 15, MUTED, True)
        line(51)
        usable = np.count_nonzero(points[COCO, 2])
        put(24, 76, f"当前动作     COCO  {usable} / 17", 15, MUTED)
        duration = "—" if rec.since is None else f"{t-rec.since:.1f} 秒"
        put(396, 76, "持续  " + duration, 15, MUTED, True)
        put(24, 111, action, 28, ACCENT)
        if action == "有效骨架不足":
            pose = "请后退，让全身入镜"
        put(24, 151, "基础姿态", 17, MUTED)
        put(396, 151, pose, 20, INK, True)
        line(177)
        put(24, 201, "原始预测   TOP 3", 15, MUTED)
        put(396, 201, "分类得分", 15, MUTED, True)
        for i in range(3):
            label, value = rec.top[i] if rec.top else ("—", None)
            y = 231+30*i
            put(24, y, f"0{i+1}", 15, MUTED)
            put(62, y, label)
            put(396, y, "—" if value is None else f"{value:.1%}", 17, INK, True)
        line(315)
        put(24, 342, "活动等级", 17, MUTED)
        put(396, 342, level, 20, ACCENT, True)
        for i, name in enumerate(("综合强度", "移动速度", "上肢强度", "下肢强度", "躯干强度")):
            y = 378+33*i
            value = scores[i] if scores is not None else np.nan
            put(24, y, name)
            d.rounded_rectangle((111, y-4, 330, y+4), 4, "#2b3d52")
            if value > 0:
                d.rounded_rectangle((111, y-4, 111+2.19*value, y+4), 4,
                                    ACCENT if not i else "#7ab6fc")
            put(396, y, f"{value:.1f}" if np.isfinite(value) else "—", 17, INK, True)
        line(537)
        latency = "—" if rec.calls_ms is None else f"{rec.calls_ms:.1f} ms"
        put(24, 562, f"骨架缓存   {rec.elapsed:.1f} / {rec.a['window']:g} 秒     {len(rec.history)} 帧")
        put(24, 592, f"采集 {fps:.1f} FPS   姿态 {pose_ms:.1f} ms   动作 {latency}", 15)
        put(24, 622, self.device, 15, MUTED)
        put(24, 652, self.camera.name, 15, MUTED)
        put(24, 682, self.camera.mode + "      Q / Esc  退出", 15, MUTED)

        h, w = frame.shape[:2]
        video = cv2.resize(frame, (round(w*720/h), 720))
        draw_skeleton(video, points)
        return np.hstack((video, cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)))
