from collections import deque
from time import perf_counter

import numpy as np
import torch

from .motion import Motion
from .skeleton import COCO, format_clip, normalize


class Recognition:
    def __init__(self, model, cfg, labels):
        self.model = model
        self.cfg = cfg
        self.labels = labels
        self.a = cfg["action"]
        self.reset()

    def reset(self):
        self.history = deque()
        self.motion = Motion(self.cfg["motion"])
        self.last = self.track = None
        self.elapsed = 0
        self.next_run = 0
        self.calls_ms = None
        self.clear_prediction()

    def clear_prediction(self):
        self.top = []
        self.calls_ms = None
        self.next_run = 0
        self.ema = self.candidate = self.current = None
        self.hits = self.misses = 0
        self.since = None

    def stabilize(self, t, prob, intensity):
        a = self.a
        self.top = [(self.labels[i], prob[i]) for i in prob.argsort()[-3:][::-1]]
        self.ema = prob if self.ema is None else (1-a["alpha"])*self.ema + a["alpha"]*prob
        second, best = self.ema.argsort()[-2:]
        reliable = (best == prob.argmax() and self.ema[best] >= a["score"]
                    and self.ema[best]-self.ema[second] >= a["margin"]
                    and intensity is not None and intensity[0] >= a["motion_floor"])
        candidate = best if reliable else None
        self.hits = self.hits+1 if candidate == self.candidate else 1
        self.candidate = candidate
        if candidate is not None and self.hits >= a["confirm"]:
            if self.current != candidate:
                self.current, self.since = candidate, t
            self.misses = 0
        elif self.current is not None:
            self.misses = 0 if candidate == self.current else self.misses+1
            if self.misses >= a["release"]:
                self.current = self.since = None

    @torch.inference_mode()
    def update(self, t, points, shape, detected):
        a, p = self.a, self.cfg["pose"]
        valid = points[:, 2] > 0
        x = points[:, :2]*np.array([shape[1], shape[0]])
        if self.last is not None and not 0 < t-self.last <= p["max_gap"]:
            self.reset()
        if valid[COCO].sum() < p["min_joints"] or not valid[[11, 12]].all():
            self.clear_prediction()
            status = "有效骨架不足" if detected else "未检测到人体"
            return status, "—", None, "—"

        center = x[11:13].mean(0)
        size = max(np.linalg.norm(x[11]-x[12]), shape[0]*0.08)
        if self.track is not None:
            old, scale = self.track
            if (np.linalg.norm(center-old) > max(size, scale)*p["switch_distance"]
                    or max(size/scale, scale/size) > p["switch_scale"]):
                self.reset()
        self.track = center, size
        self.last = t
        pose, scores, level = self.motion.update(t, x, valid)
        q = self.history
        q.append((t, normalize(points)))
        while len(q) > 1 and q[1][0] <= t-a["window"]:
            q.popleft()
        self.elapsed = min(t-q[0][0], a["window"])
        if self.elapsed + 1e-6 < a["window"]:
            return "缓存中", pose, scores, level
        if t + 1e-6 >= self.next_run:
            self.next_run = t+1/a["hz"]
            batch, coverage = format_clip(q, a["window"], a["window"]/a["min_samples"])
            if len(q) < a["min_samples"] or coverage < a["min_coverage"]:
                self.clear_prediction()
                self.next_run = t
                return "有效序列不足", pose, scores, level
            start = perf_counter()
            prob = self.model(torch.from_numpy(batch).cuda()).softmax(-1)[0].cpu().numpy()
            self.calls_ms = 1000*(perf_counter()-start)
            self.stabilize(t, prob, scores)
        if scores is None or scores[0] < a["motion_floor"]:
            self.current = self.since = self.candidate = None
            self.hits = 0
        action = self.labels[self.current] if self.current is not None else "未知"
        return action, pose, scores, level
