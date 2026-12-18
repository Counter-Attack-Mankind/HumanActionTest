from collections import deque

import numpy as np
from numpy.linalg import norm

LEVELS = ["静止", "极低", "低", "中等", "高", "剧烈"]
TORSO = [11, 12, 23, 24]


def posture(x, valid, scale, cfg):
    hips = x[23:25].mean(0)
    axis = hips - x[11:13].mean(0)
    tilt = np.degrees(np.arctan2(abs(axis[0]), axis[1]))
    legs = [x[[i, i+2, i+4]] for i in (23, 24) if valid[[i, i+2, i+4]].all()]
    if not legs:
        return "弯腰倾斜" if tilt >= cfg["bend_angle"] else "下肢不可见"
    hip, knee, ankle = np.mean(legs, axis=0)
    if tilt >= cfg["lying_angle"] and abs(ankle[1]-hip[1]) < scale:
        return "躺卧"
    angles = []
    for h, k, a in legs:
        u, v = h-k, a-k
        cosine = np.dot(u, v) / max(norm(u)*norm(v), 1e-6)
        angles.append(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
    bend = np.mean(angles)
    height = (knee[1] - hip[1])/scale
    if bend < cfg["squat_knee"] and (height < -cfg["squat_height"] or tilt > cfg["squat_tilt"]):
        return "下蹲"
    if tilt > cfg["bend_angle"]:
        return "弯腰"
    if bend < cfg["sit_knee"] or abs(height) < cfg["squat_height"]:
        return "坐姿"
    return "站立"


class Motion:
    def __init__(self, cfg):
        self.cfg = cfg
        self.history = deque()
        self.smooth = None

    def update(self, t, x, valid):
        cfg = self.cfg
        if not valid[TORSO].all():
            self.history.clear()
            self.smooth = None
            return "躯干不完整", None, "—"
        center = x[23:25].mean(0)
        scale = max(norm(x[11:13].mean(0)-center), norm(x[11]-x[12]), 1)
        pose = posture(x, valid, scale, cfg)
        q = self.history
        q.append((t, x, valid, center, scale))
        while len(q) > 1 and t-q[1][0] >= cfg["interval"]:
            q.popleft()
        prev, old, mask, origin, size = q[0]
        if t-prev < cfg["interval"]:
            return pose, None, "—"

        dt = (t-prev)*(scale+size)/2
        relative = norm((x-center)-(old-origin), axis=1)/dt
        common = valid & mask
        speeds = [norm(center-origin)/dt]
        for indices in ([13, 14, 15, 16], [25, 26, 27, 28], TORSO):
            selected = relative[indices][common[indices]]
            speeds.append(np.sqrt(np.mean(selected**2)) if selected.size else np.nan)
        scores = np.clip(100*(np.array(speeds)-cfg["noise"])/cfg["full_speed"], 0, 100)
        if self.smooth is not None:
            alpha = 1-np.exp(-(t-q[-2][0])/cfg["smoothing"])
            scores = np.where(np.isfinite(self.smooth), self.smooth*(1-alpha)+scores*alpha, scores)
        self.smooth = scores
        good = np.isfinite(scores)
        total = np.average(scores[good], weights=np.asarray(cfg["weights"])[good])
        level = LEVELS[np.searchsorted(cfg["levels"], total, side="right")]
        if pose == "站立" and scores[2] > cfg["walk_legs"] and scores[0] > cfg["walk_speed"]:
            pose = "行走"
        elif level == "静止":
            pose += " · 静止"
        return pose, np.r_[total, scores], level
