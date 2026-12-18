import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .pose import CONNECTIONS
from .skeleton import COCO, REGIONS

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

        self.debug = False

    def render(self, frame, points, rec, result, t, fps, pose_ms):
        panel = Image.new("RGB", (440, 720), "#111c2c")
        d = ImageDraw.Draw(panel)
        motion = rec.motion
        scores = motion.scores

        def put(x, y, value, size=17, color=INK, right=False):
            d.text((x, y), str(value), fill=color, font=self.fonts[size],
                   anchor="rm" if right else "lm")

        def row(y, name, value, color=INK, size=17):
            put(22, y, name, size, MUTED)
            put(418, y, value, size, color, True)

        def line(y):
            d.line((22, y, 418, y), "#304357")

        def number(value):
            return "—" if value is None else f"{value:.1f}"

        row(26, rec.status, rec.tracker.view, ACCENT)
        line(49)
        put(22, 76, "当前动作", 15, MUTED)
        if rec.since is not None:
            put(418, 76, f"得分 {rec.score:.1%}    持续 {t-rec.since:.1f} 秒", 15, INK, True)
        put(22, 112, result, 28, ACCENT)
        row(152, "基础姿态", motion.pose if rec.status == "已检测" else "—")
        line(176)
        if self.debug:
            row(198, "原始 120 类", "TOP 3", ACCENT, 15)
            for i in range(3):
                name, value = rec.top[i] if rec.top else ("—", None)
                row(224+i*24, f"{i+1}   {name}", "—" if value is None else f"{value:.2%}", INK, 15)
            target = "—" if rec.selected is None else f"A{rec.selected+1}  {rec.labels[rec.selected]}"
            row(303, "目标候选", target, ACCENT)
            row(331, "筛选结果", rec.reason, INK, 15)
            line(350)
            for x, title in ((22, "区域"), (126, "实测点"), (238, "可靠度"), (357, "强度")):
                put(x, 372, title, 15, MUTED)
            for i, (name, (count, quality)) in enumerate(rec.tracker.regions.items()):
                y = 398+25*i
                put(22, y, name, 15)
                put(126, y, f"{count} / {len(REGIONS[name])}", 15)
                put(238, y, f"{quality:.0%}", 15, ACCENT if count else MUTED)
                put(387, y, number(scores["全身" if name == "整体" else name]), 15, INK, True)
            count = np.count_nonzero(points[:, 2])
            coco = np.count_nonzero(points[COCO, 2])
            row(579, f"实测 {count}/33    COCO {coco}/17",
                f"缓存 {rec.elapsed:.1f}/{rec.a['window']:g} 秒 · {len(rec.history)} 帧", INK, 15)
            row(606, f"上肢 {number(scores['上肢'])}   下肢 {number(scores['下肢'])}",
                f"可见区域 {number(scores['可见区域'])}", INK, 15)
        else:
            row(204, "整体移动", motion.movement)
            row(238, "活动区域", " · ".join(motion.active) or "—", INK, 15)
            row(272, "可见区域活动等级", motion.level, ACCENT)
            for i, name in enumerate(("全身", "可见区域", "上肢", "下肢", "躯干", "头部", "平移")):
                y = 316+i*35
                value = scores[name]
                put(22, y, name + ("强度" if name != "平移" else "速度"))
                d.rounded_rectangle((140, y-4, 343, y+4), 4, "#2b3d52")
                if value is not None and value > 0:
                    d.rounded_rectangle((140, y-4, 140+2.03*value, y+4), 4,
                                        ACCENT if i < 2 else "#7ab6fc")
                put(418, y, number(value), 17, INK, True)
            row(569, "骨架缓存", f"{rec.elapsed:.1f} / {rec.a['window']:g} 秒", INK, 15)
            put(22, 603, self.device, 15, MUTED)
        line(625)
        latency = "—" if rec.calls_ms is None else f"{rec.calls_ms:.1f} ms"
        put(22, 645, f"采集 {fps:.1f} FPS    姿态 {pose_ms:.1f} ms    动作 {latency}", 15)
        put(22, 670, self.camera.name, 15, MUTED)
        row(695, self.camera.mode, ("D 返回" if self.debug else "D 调试") + "    Q / Esc 退出", ACCENT, 15)

        h, w = frame.shape[:2]
        video = cv2.resize(frame, (round(w*720/h), 720))
        draw_skeleton(video, points)
        return np.hstack((video, cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)))
