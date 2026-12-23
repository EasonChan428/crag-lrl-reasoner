# -*- coding: utf-8 -*-
"""模块②：对比式重排（Contrastive Reranker, CR）。

为什么检索完还要重排？
  向量召回只看"整体语义相似"，在小知识库里非常容易被三件事带偏：
    (a) 近义病害——同为"叶片长斑"，语义都很像；
    (b) 噪声文档——讲施肥/灌溉，作物名相同、主题不同；
    (c) 一个病害 3 个问题（症状/防治/病原）共享同一段文档，
        召回没问题，但"问症状却拿到防治段落"在生成端更容易诱发幻觉。

本模块的对比学习构造：
  对每个问题 q，正样本 = 金标文档 d+，负样本 = 检索 top-N 中除 d+ 外的文档 d-。
  用 pairwise margin loss 训练一个线性打分器：
      L = max(0, margin - (s(q, d+) - s(q, d-)))
  打分器只看 6 个**可解释**特征（见 FEATURES），所以可以逐项拆开讲清楚
  每个特征贡献了多少，答辩时也能现场解释为什么某条候选被过滤掉。
"""
import random

from .util import cosine, tokenize, normalize

FEATURES = [
    "跨语言语义相似度",   # 编码器余弦
    "术语对齐命中",       # 双语术语表命中（问题语言 ↔ 文档语言）
    "字面重合度",         # 同语言时的 n-gram 重合
    "主题密度",           # 文档命中的病害术语数（噪声文档低）
    "稀疏检索分",         # BM25 归一化分（单语基线信号）
    "长度偏置",           # 文档长度归一化后的先验
]
NFEAT = len(FEATURES)


class ContrastiveReranker:
    def __init__(self, margin=0.35, lr=0.08, epochs=120, seed=11):
        self.w = [0.0] * NFEAT
        self.b = 0.0
        self.margin = margin
        self.lr = lr
        self.epochs = epochs
        self.seed = seed
        self.trace = []          # 训练过程中的平均 loss
        self.threshold = 0.0     # 过滤阈值（在验证集上调）
        self.term_index = None

    # ---------------------------------------------------------- 特征
    def prepare(self, kb):
        """建立双语术语索引与文档主题密度缓存。"""
        zh2sw = {}
        sw2zh = {}
        for zh, sw in kb["terms"]:
            zh2sw[normalize(zh)] = normalize(sw)
            sw2zh[normalize(sw)] = normalize(zh)
        self.zh2sw, self.sw2zh = zh2sw, sw2zh
        self.disease_zh = {normalize(d["name"]) for d in kb["diseases"]}
        self.disease_sw = {normalize(d["name_sw"]) for d in kb["diseases"]}
        self.crop_zh = {normalize(d["crop"]) for d in kb["diseases"]}
        self.crop_sw = {normalize(d["crop_sw"]) for d in kb["diseases"]}

    def detect_terms(self, text, lang):
        """从一句问题里抽出它提到的病害/作物术语。"""
        t = normalize(text)
        if lang == "zh":
            dz = [x for x in self.disease_zh if x and x in t]
            cz = [x for x in self.crop_zh if x and x in t]
            return set(dz), set(cz)
        ds = [x for x in self.disease_sw if x and x in t]
        cs = [x for x in self.crop_sw if x and x in t]
        return set(ds), set(cs)

    def topic_density(self, doc):
        t = normalize(doc["text"])
        return len([x for x in self.disease_zh if x and x in t])

    def featurize(self, q, doc, enc, q_vec=None, bm25_norm=0.0, cache=None):
        """计算 (问题, 候选文档) 的 6 维特征。"""
        if cache is None:
            cache = {}
        d_vec = cache.get(doc["id"])
        if d_vec is None:
            d_vec = enc.encode(doc["text"], doc["lang"])
            cache[doc["id"]] = d_vec
        if q_vec is None:
            q_vec = enc.encode(q["text"], q["lang"])
        f_sem = cosine(q_vec, d_vec)

        # 术语对齐：问题里的术语（本语言）能否与文档里的术语（另一语言）对上
        q_dis, q_crop = self.detect_terms(q["text"], q["lang"])
        d_dis, d_crop = self.detect_terms(doc["text"], doc["lang"])
        mapped_d_dis = {self.zh2sw.get(x, x) for x in d_dis} if doc["lang"] != q["lang"] else d_dis
        mapped_d_crop = {self.zh2sw.get(x, x) for x in d_crop} if doc["lang"] != q["lang"] else d_crop
        f_term = 0.0
        if q_dis & mapped_d_dis:
            f_term += 1.0
        if q_crop & mapped_d_crop:
            f_term += 0.5
        if not q_dis and doc["kind"] == "kb":
            f_term += 0.1   # 问题没点名具体病害时，真实病害文档略占优

        # 字面重合（同语言才有效，跨语言时自然接近 0）
        q_tok = set(tokenize(q["text"], q["lang"]))
        d_tok = set(tokenize(doc["text"], doc["lang"]))
        inter = len(q_tok & d_tok)
        f_lex = inter / (len(q_tok) + 1e-6) if q["lang"] == doc["lang"] else 0.0

        f_dens = min(1.0, self.topic_density(doc) / 3.0)
        f_bm = bm25_norm
        f_len = min(1.0, len(doc["text"]) / 120.0)
        return [f_sem, f_term, f_lex, f_dens, f_bm, f_len]

    def score(self, feats):
        return sum(w * f for w, f in zip(self.w, feats)) + self.b

    # ---------------------------------------------------------- 训练
    def fit(self, samples, verbose=True):
        """samples: [ (feat_pos, [feat_neg, ...]), ... ]，pairwise margin loss。"""
        rng = random.Random(self.seed)
        for ep in range(1, self.epochs + 1):
            rng.shuffle(samples)
            total, cnt = 0.0, 0
            for fpos, fnegs in samples:
                sp = self.score(fpos)
                for fneg in fnegs:
                    sn = self.score(fneg)
                    gap = sp - sn
                    loss = max(0.0, self.margin - gap)
                    total += loss
                    cnt += 1
                    if loss <= 0:
                        continue
                    # dL/dw = -(fpos - fneg)
                    for k in range(NFEAT):
                        g = -(fpos[k] - fneg[k])
                        self.w[k] -= self.lr * g
                    self.b -= self.lr * (-0.0)
            self.trace.append(total / max(1, cnt))
            if verbose and (ep % 40 == 0 or ep == 1):
                print("    [reranker] epoch {}/{}  hinge loss = {:.4f}  "
                      "|w| = {:.2f}".format(ep, self.epochs, self.trace[-1],
                                            sum(abs(x) for x in self.w)))
        # 权重归一化：让打分尺度与特征尺度解耦，阈值才可解释、可跨数据复用
        nrm = sum(x * x for x in self.w) ** 0.5
        if nrm > 1e-9:
            self.w = [x / nrm for x in self.w]
            self.b = self.b / nrm
        if verbose:
            print("    [reranker] 归一化后 |w|₂ = 1.000，b = {:+.3f}".format(self.b))
        return self.trace

    # ---------------------------------------------------------- 推理
    def rerank(self, q, candidates, enc, cache=None):
        """candidates: [(doc, bm25_score)] → [(doc, score)]，按分数降序。"""
        if cache is None:
            cache = {}
        qv = enc.encode(q["text"], q["lang"])
        max_bm = max([s for _, s in candidates], default=1.0) or 1.0
        out = []
        for doc, bm in candidates:
            feats = self.featurize(q, doc, enc, q_vec=qv, bm25_norm=bm / max_bm, cache=cache)
            out.append((doc, self.score(feats), feats))
        out.sort(key=lambda x: -x[1])
        return out

    def tune_threshold(self, grid, evaluator):
        """在验证集上网格搜索过滤阈值，返回使综合指标最好的阈值。"""
        best = (None, -1.0)
        curve = []
        for th in grid:
            score = evaluator(th)
            curve.append((th, score))
            if score > best[1]:
                best = (th, score)
        self.threshold = best[0]
        return self.threshold, curve
