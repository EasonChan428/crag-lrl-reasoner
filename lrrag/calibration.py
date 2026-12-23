# -*- coding: utf-8 -*-
"""模块⑤：置信度校准（Confidence Calibration）。

为什么需要它？
  报告五里"事实一致性校验"输出的是一个自己定的加权分 support，它**不是概率**：
  support=0.87 到底意味着 87% 正确吗？不知道。系统要敢于拒答，就必须先知道
  "自己什么时候其实不确定"。这一模块把 support 映射成**经过校准的正确率**。

做法（Platt scaling，一维逻辑回归）：
  p = sigmoid(a · support + b)，(a, b) 在 dev 集上以最小化负对数似然学习。
评价：ECE（期望校准误差，分箱后 |平均置信度 − 实际准确率| 的加权和）、
      Brier 分数、以及 risk–coverage 曲线（覆盖率 vs 准确率，AURC 越小越好）。
"""
import math


class PlattCalibrator:
    def __init__(self, iters=600, lr=0.6):
        self.a, self.b = 1.0, 0.0
        self.iters = iters
        self.lr = lr
        self.trace = []

    @staticmethod
    def _sig(z):
        if z >= 0:
            return 1.0 / (1.0 + math.exp(-z))
        e = math.exp(z)
        return e / (1.0 + e)

    def fit(self, scores, labels):
        n = len(scores)
        for _ in range(self.iters):
            ga = gb = 0.0
            loss = 0.0
            for s, y in zip(scores, labels):
                p = self._sig(self.a * s + self.b)
                p = min(max(p, 1e-9), 1 - 1e-9)
                loss -= y * math.log(p) + (1 - y) * math.log(1 - p)
                d = p - y
                ga += d * s
                gb += d
            self.a -= self.lr * ga / n
            self.b -= self.lr * gb / n
            self.trace.append(loss / n)
        return self

    def predict(self, score):
        return self._sig(self.a * score + self.b)

    def transform(self, scores):
        return [self.predict(s) for s in scores]

    def state(self):
        return dict(a=round(self.a, 6), b=round(self.b, 6), trace=self.trace[-1:])


def ece(probs, labels, bins=10):
    """期望校准误差 + 分箱明细（可靠性图也就是它画出来的）。"""
    if not probs:
        return 0.0, []
    detail = []
    total = len(probs)
    for k in range(bins):
        lo, hi = k / bins, (k + 1) / bins
        idx = [i for i, p in enumerate(probs) if lo <= p < hi or (k == bins - 1 and p == 1.0)]
        if not idx:
            continue
        conf = sum(probs[i] for i in idx) / len(idx)
        acc = sum(labels[i] for i in idx) / len(idx)
        detail.append(dict(lo=lo, hi=hi, n=len(idx), conf=round(conf, 4), acc=round(acc, 4)))
    val = sum(abs(d["conf"] - d["acc"]) * d["n"] for d in detail) / total
    return val, detail


def brier(probs, labels):
    return sum((p - y) ** 2 for p, y in zip(probs, labels)) / max(1, len(probs))


def risk_coverage(probs, labels, steps=20):
    """按置信度从高到低接受，画"覆盖率—准确率"曲线；AURC = 曲线下面积（越小越好）。"""
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    pts = []
    for k in range(1, steps + 1):
        cov = k / steps
        take = max(1, int(round(cov * len(order))))
        acc = sum(labels[i] for i in order[:take]) / take
        pts.append((cov, acc))
    aurc = sum(a for _c, a in pts) / len(pts)
    return dict(points=pts, aurc=aurc)


def pick_threshold(probs, labels, max_reject=0.35):
    """在"拒答率不超过 max_reject"的约束下，选使剩余回答准确率最高的阈值。"""
    best = (0.0, -1.0, 0.0)
    for i in range(1, 50):
        th = i / 50
        kept = [j for j, p in enumerate(probs) if p >= th]
        if not kept:
            continue
        reject = 1 - len(kept) / len(probs)
        if reject > max_reject:
            continue
        acc = sum(labels[j] for j in kept) / len(kept)
        if acc > best[1]:
            best = (th, acc, reject)
    return dict(threshold=best[0], acc=best[1], reject=best[2])
