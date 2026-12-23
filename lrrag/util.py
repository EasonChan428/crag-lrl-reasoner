# -*- coding: utf-8 -*-
"""通用工具：文本归一化、分词、哈希向量化、余弦相似度、BM25、指标统计。

设计原则：
1. 零第三方依赖（仅 Python 标准库），保证任何机器 clone 下来即可运行；
2. 所有随机过程都走显式 seed，实验结果可复现；
3. 特征维度、词表全部由稳定 md5 哈希决定，跨平台一致（不用 Python 内置 hash，
   因为它带进程级随机盐，会导致两次运行结果不同）。
"""
import hashlib
import math
import re
import unicodedata
from collections import Counter

# ---------------------------------------------------------------- 文本归一化

_PUNCT_RE = re.compile(r"[\s\u3000!-/:-@\[-`{-~，。、；：？！“”‘’（）《》〈〉【】—…·]+")

# 中文停用词（少量，够用即可）
ZH_STOP = set("的 了 和 与 及 或 是 在 有 对 将 把 被 为 由 从 中 上 下 等 呢 吗 什么 哪些 如何 怎么 怎样".split())
SW_STOP = set("ya wa za la kwa ni na katika juu ya nini jinsi gani zaidi sana hii hiyo".split())


def normalize(text):
    """全角转半角 + 小写 + 去标点，返回纯文本。"""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return _PUNCT_RE.sub(" ", text).strip()


def tokenize(text, lang="zh"):
    """分词。

    zh: 单字 + 字二元组（中文无空格，用 bigram 抓局部搭配）
    sw: 词 + 词内 4-gram（斯瓦希里语黏着性强，前缀/后缀携带大量形态信息）
    """
    text = normalize(text)
    if lang == "zh":
        chars = [c for c in text if not c.isspace()]
        toks = [c for c in chars if c not in ZH_STOP]
        toks += [a + b for a, b in zip(chars, chars[1:])]
        return toks
    words = [w for w in text.split() if w not in SW_STOP]
    toks = list(words)
    for w in words:
        if len(w) >= 5:
            toks += [w[i:i + 4] for i in range(len(w) - 3)]
    return toks


def stable_hash(token):
    """稳定哈希（md5 前 8 字节），避免内置 hash 的随机盐。"""
    return int.from_bytes(hashlib.md5(token.encode("utf-8")).digest()[:8], "big")


# ------------------------------------------------------------ 哈希向量化

class HashingVectorizer:
    """把文本映射成定长稠密向量（hashing trick + sublinear tf + L2 归一化）。

    这是"便宜的"字符级特征，两个语言各自独立编码，**语义空间不共享**——
    这正是普通单语 RAG 的出发点，也是它在跨语言检索上失败的原因。
    """

    def __init__(self, dim=256):
        self.dim = dim

    def transform(self, text, lang="zh"):
        toks = tokenize(text, lang)
        tf = Counter(toks)
        vec = [0.0] * self.dim
        for tok, c in tf.items():
            h = stable_hash(tok)
            idx = h % self.dim
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[idx] += sign * (1.0 + math.log(c))
        return l2norm(vec)


def l2norm(vec):
    n = math.sqrt(sum(v * v for v in vec))
    if n <= 1e-12:
        return list(vec)
    return [v / n for v in vec]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cosine(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


# ------------------------------------------------------------------ BM25

class BM25:
    """经典稀疏检索，作为"普通单语 RAG"的检索器基线。"""

    def __init__(self, docs, lang="zh", k1=1.2, b=0.75):
        self.lang = lang
        self.k1, self.b = k1, b
        self.docs = docs
        self.tfs = [Counter(tokenize(d["text"], lang)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.avg = sum(self.lens) / max(1, len(self.lens))
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def search(self, query, topk=10):
        qt = tokenize(query, self.lang)
        scored = []
        for i, tf in enumerate(self.tfs):
            s = 0.0
            for t in qt:
                if t not in tf:
                    continue
                f = tf[t]
                denom = f + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                s += self.idf.get(t, 0.0) * f * (self.k1 + 1) / denom
            scored.append((s, i))
        scored.sort(key=lambda x: -x[0])
        return [(i, s) for s, i in scored[:topk]]


# --------------------------------------------------------------- 指标

def recall_at_k(ranked_ids, gold_id, k):
    return 1.0 if gold_id in ranked_ids[:k] else 0.0


def mrr(ranked_ids, gold_id):
    for r, i in enumerate(ranked_ids, 1):
        if i == gold_id:
            return 1.0 / r
    return 0.0


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def pct(x):
    return "{:.2f}%".format(100.0 * x)


# --------------------------------------------------------------- 输出

def md_table(headers, rows, aligns=None):
    """生成 markdown 表格字符串。"""
    cols = len(headers)
    aligns = aligns or ["---"] * cols
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join(aligns) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def hr(title="", width=78):
    if not title:
        return "-" * width
    pad = max(0, width - len(title) - 2)
    left = pad // 2
    return "-" * left + " " + title + " " + "-" * (pad - left)
