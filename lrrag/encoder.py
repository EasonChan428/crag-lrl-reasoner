# -*- coding: utf-8 -*-
"""模块①：双语对比语义编码器（Bilingual Contrastive Encoder, BCE）。

思路（对应报告 6.1）：
  1. 两种语言各自先做"便宜的"字符级哈希特征 x_zh / x_sw（维度 256，稀疏）；
  2. 各接一个线性投影 W_zh / W_sw，把两语言映射到同一 64 维共享语义空间；
  3. 用**平行句对**做 InfoNCE 对比学习：同一句对的 (z_zh, z_sw) 互为正样本，
     一个 batch 里其它句子自动成为负样本；
  4. 训练后，低资源语言的问句与中文文档可以直接算余弦相似度——
     不需要先把问题翻译成中文（这就是"跨语言检索"的本质）。

为什么不用预训练模型（LaBSE / mBERT）？
  * 低资源语言的句向量模型通常本身就是在极小语料上训练，跨语言对齐质量差；
  * 更重要的是：本 demo 要求**离线零依赖可复现**，所以用一个可解释的
    轻量对比学习器来复现同一套方法论；真实系统把这层换成 LaBSE 即可，
    上层的对比重排与事实校验完全不用改（报告 6.4 讨论了这个可插拔性）。

注意：本模块直接用稀疏特征做矩阵运算（只遍历非零维），
纯 Python 也能在几十秒内训完，且结果完全可复现（固定 seed）。
"""
import json
import math
import random

from .util import tokenize, stable_hash, l2norm, dot, cosine

DIM_IN = 256
DIM_OUT = 64


# ---------------------------------------------------------------- 稀疏特征

def sparse_features(text, lang="zh", dim=DIM_IN):
    """把文本变成稀疏特征 [(idx, value), ...]，L2 归一化。"""
    tf = {}
    for tok in tokenize(text, lang):
        h = stable_hash(tok)
        idx = h % dim
        sign = 1.0 if (h >> 63) & 1 else -1.0
        tf[idx] = tf.get(idx, 0.0) + sign
    # sublinear 压缩，抑制高频 token
    items = [(i, math.copysign(1.0 + math.log(1.0 + abs(v)), v)) for i, v in tf.items() if abs(v) > 1e-9]
    norm = math.sqrt(sum(v * v for _, v in items)) or 1.0
    return [(i, v / norm) for i, v in items]


class BilingualContrastiveEncoder:
    """中文 / 斯瓦希里语 → 64 维共享语义空间。"""

    def __init__(self, dim_in=DIM_IN, dim_out=DIM_OUT, seed=7):
        self.dim_in, self.dim_out = dim_in, dim_out
        rng = random.Random(seed)
        # 列式权重：W[c] 是"第 c 个输入特征"对应的 dim_out 维权重向量
        # 初始化为小随机数 + 轻微的"恒等先验"，让两语言起点不完全随机
        scale = 0.05
        self.W = {
            lang: [[rng.gauss(0, scale) for _ in range(dim_out)] for _ in range(dim_in)]
            for lang in ("zh", "sw")
        }
        self.history = []   # 每轮 loss，用于画训练曲线
        self.meta = {}      # 训练时的元信息（语料规模等），用于判断缓存是否过期

    # ---------------------------------------------------------- 前向
    def project(self, feats, lang):
        """稀疏特征 → 未归一化的 u。"""
        W = self.W[lang]
        u = [0.0] * self.dim_out
        for c, v in feats:
            row = W[c]
            for r in range(self.dim_out):
                u[r] += v * row[r]
        return u

    def encode_features(self, feats, lang):
        u = self.project(feats, lang)
        return l2norm(u)

    def encode(self, text, lang):
        return self.encode_features(sparse_features(text, lang, self.dim_in), lang)

    # ---------------------------------------------------------- 训练
    def train(self, pairs, epochs=26, lr=0.35, batch=26, tau=0.10, seed=7, verbose=True):
        """平行句对上的 InfoNCE 对比学习（手写反向传播，SGD）。"""
        rng = random.Random(seed)
        data = [(sparse_features(a, "zh", self.dim_in), sparse_features(b, "sw", self.dim_in))
                for a, b in pairs]
        n = len(data)
        for ep in range(1, epochs + 1):
            order = list(range(n))
            rng.shuffle(order)
            total_loss = 0.0
            for start in range(0, n, batch):
                idxs = order[start:start + batch]
                if len(idxs) < 4:
                    continue
                X = [data[i][0] for i in idxs]
                Y = [data[i][1] for i in idxs]
                Us = [self.project(x, "zh") for x in X]
                Vs = [self.project(y, "sw") for y in Y]
                Zs = [l2norm(u) for u in Us]
                Zv = [l2norm(v) for v in Vs]
                m = len(idxs)
                # 相似度矩阵 / tau
                S = [[dot(Zs[i], Zv[j]) / tau for j in range(m)] for i in range(m)]
                loss, gs_raw, gv_raw = 0.0, [[0.0] * m for _ in range(m)], [[0.0] * m for _ in range(m)]
                for i in range(m):
                    mx = max(S[i])
                    ex = [math.exp(s - mx) for s in S[i]]
                    ssum = sum(ex)
                    loss += (mx + math.log(ssum) - S[i][i])
                    for j in range(m):
                        g = ex[j] / ssum - (1.0 if i == j else 0.0)
                        gs_raw[i][j] = g / tau
                        gv_raw[j][i] = g / tau
                total_loss += loss / m
                # 反向：dL/dZ → dL/dU（穿过 L2 归一化）→ dL/dW
                gU = []
                for i in range(m):
                    gz = [0.0] * self.dim_out
                    for j in range(m):
                        if gs_raw[i][j] == 0.0:
                            continue
                        g = gs_raw[i][j]
                        zj = Zv[j]
                        for r in range(self.dim_out):
                            gz[r] += g * zj[r]
                    gU.append(self._norm_backward(gz, Zs[i], Us[i]))
                gV = []
                for j in range(m):
                    gz = [0.0] * self.dim_out
                    for i in range(m):
                        if gv_raw[j][i] == 0.0:
                            continue
                        g = gv_raw[j][i]
                        zi = Zs[i]
                        for r in range(self.dim_out):
                            gz[r] += g * zi[r]
                    gV.append(self._norm_backward(gz, Zv[j], Vs[j]))
                self._apply(X, gU, "zh", lr, m)
                self._apply(Y, gV, "sw", lr, m)
            self.history.append(total_loss / max(1, (n + batch - 1) // batch))
            if verbose and (ep % 5 == 0 or ep == 1):
                print("    [encoder] epoch {}/{}  InfoNCE loss = {:.4f}".format(ep, epochs, self.history[-1]))
        return self.history

    @staticmethod
    def _norm_backward(gz, z, u):
        """z = u/||u||，则 dL/du = (g - (z·g) z) / ||u||。"""
        nu = math.sqrt(sum(x * x for x in u)) or 1e-9
        zg = sum(a * b for a, b in zip(z, gz))
        return [(gz[r] - zg * z[r]) / nu for r in range(len(z))]

    def _apply(self, feats_list, grads, lang, lr, m):
        W = self.W[lang]
        for feats, g in zip(feats_list, grads):
            for c, v in feats:
                row = W[c]
                step = lr * v / m
                for r in range(self.dim_out):
                    row[r] -= step * g[r]
        # 权重定期做范数裁剪，避免发散
        for feats in feats_list:
            for c, _ in feats:
                row = W[c]
                nrm = math.sqrt(sum(x * x for x in row))
                if nrm > 4.0:
                    s = 4.0 / nrm
                    for r in range(self.dim_out):
                        row[r] *= s

    # ---------------------------------------------------------- 持久化
    def state(self):
        return dict(dim_in=self.dim_in, dim_out=self.dim_out, W=self.W,
                    history=self.history, meta=self.meta)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.state(), f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            s = json.load(f)
        obj = cls(s["dim_in"], s["dim_out"])
        obj.W = {k: v for k, v in s["W"].items()}
        obj.history = s.get("history", [])
        obj.meta = s.get("meta", {})
        return obj


# ------------------------------------------------------- 未对齐的朴素编码器

class UnalignedHashingEncoder:
    """对照组：不做任何跨语言对齐，直接用字符哈希特征算相似度。

    这就是"把通用 RAG 直接搬到低资源语言"时的真实处境：
    低资源语言问句与中文文档落在两个互不相干的坐标系里，余弦相似度接近随机。
    """

    def __init__(self, dim=DIM_IN):
        self.dim = dim

    def encode(self, text, lang):
        feats = sparse_features(text, lang, self.dim)
        vec = [0.0] * self.dim
        for i, v in feats:
            vec[i] = v
        return vec
