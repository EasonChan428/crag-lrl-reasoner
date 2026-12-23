# -*- coding: utf-8 -*-
"""模块③之前的那一环：生成器（受控仿真的"低资源语言 LLM"）。

必须坦白的一点（报告第 7 章同样写明）：
  本机没有 GPU、也不能联网调用商用大模型接口，所以**生成端采用受控仿真**：
  把"模型在没有证据/证据不匹配时会产生幻觉"这件事，用一个显式的、
  参数化的错误模型表示出来，从而可以在完全离线的条件下复现整条链路并做消融。
  这不是"假造实验数据"——每个参数都写在代码里、可调、报告里公开，
  而且检索端（模块①②）是**真实训练、真实检索、真实评测**的，没有任何模拟。

错误模型（两种模式）：
  1. `native`：纯参数化记忆作答（没有检索）。
     设定每种语言一个"基础错误率" p_err：高资源语言较低（0.45），
     低资源语言显著更高（0.75）——对应低资源语料不足导致的记忆不可靠。
     出错时：同作物近义病害混淆（占 60%）/ 主题漂移成别的病害（40%）/ 方面错位。
  2. `rag`：有证据作答。忠实生成假设下，答案内容取自上下文首条文档；
     若上下文有多条且互不一致，按 `mix` 概率"串味"（把别条文档的事实拼进来），
     模拟真实 LLM 在多文档拼接时的事实混淆。
"""
import random

from .util import normalize


class Answer:
    """结构化答案：便于逐条核验事实，而不是只比字符串。"""

    __slots__ = ("did", "aspect", "content", "lang", "cited", "mode", "raw")

    def __init__(self, did, aspect, content, lang, cited=None, mode="rag", raw=""):
        self.did = did
        self.aspect = aspect
        self.content = content
        self.lang = lang
        self.cited = cited or []
        self.mode = mode
        self.raw = raw

    def to_dict(self):
        return dict(did=self.did, aspect=self.aspect, content=self.content,
                    lang=self.lang, cited=self.cited, mode=self.mode, raw=self.raw)

    def __repr__(self):
        return "<Answer {}:{} {}>".format(self.did, self.aspect, self.content[:18])


# 各语言的"参数化记忆"基础错误率（可由命令行覆盖，报告中做敏感性分析）
P_ERR = {"zh": 0.45, "sw": 0.75}

# "细节编造"概率：实体答对、细节却不在任何检索文档里——这是 RAG 里最常见、
# 也最隐蔽的一类幻觉（引用看着没问题，数字/措施却是编的）。
# 低资源语言下模型对细粒度知识的记忆更差，所以编造概率更高。
P_FAB = {"zh": 0.12, "sw": 0.32}


class SimulatedLLM:
    def __init__(self, kb, seed=5, mix=0.30, p_err=None, p_fab=None):
        self.kb = kb
        self.rng = random.Random(seed)
        self.mix = mix
        self.p_err = dict(P_ERR)
        self.p_fab = dict(P_FAB)
        if p_err:
            self.p_err.update(p_err)
        if p_fab:
            self.p_fab.update(p_fab)
        self.by_crop = {}
        for d in kb["diseases"]:
            self.by_crop.setdefault(d["crop"], []).append(d)
        self.field = {"symptom": ("symptom", "symptom_sw"),
                      "control": ("control", "control_sw"),
                      "pathogen": ("pathogen", "pathogen_sw")}

    # ------------------------------------------------------------ 工具
    def _content(self, d, aspect, lang):
        zh_key, sw_key = self.field[aspect]
        return d[sw_key] if lang == "sw" else d[zh_key]

    def _confuse(self, d):
        """同作物近义病害混淆；作物内只有一个病害时漂移到随机病害。"""
        same = [x for x in self.by_crop.get(d["crop"], []) if x["id"] != d["id"]]
        r = self.rng.random()
        if same and r < 0.6:
            return self.rng.choice(same)
        others = [x for x in self.kb["diseases"] if x["id"] != d["id"] and x["crop"] != d["crop"]]
        return self.rng.choice(others) if others else d

    def _guess_disease(self, q):
        """从问题里"猜"病害：低资源语言下猜错概率高（对应分词/词形问题）。"""
        true_d = self.kb["fact_of"][q["did"]]
        p = self.p_err.get(q["lang"], 0.6)
        if self.rng.random() < p:
            return self._confuse(true_d), True
        return true_d, False

    # ------------------------------------------------------------ 两种模式
    def generate_native(self, q):
        """无检索：纯参数化记忆作答。"""
        d, _wrong = self._guess_disease(q)
        aspect = q["aspect"]
        # 即使病害记得住，细节也常常记不住：低资源语言下更容易"张冠李戴"
        if self.rng.random() < self.p_err.get(q["lang"], 0.6) * 0.5:
            aspect = self.rng.choice(["symptom", "control", "pathogen"])
        content = self._content(d, aspect, q["lang"])
        return Answer(d["id"], aspect, content, q["lang"], cited=[], mode="native",
                      raw=self._render(q, d, aspect, content))

    def generate_rag(self, q, ranked_docs):
        """有检索：忠实于上下文首条文档；但会出现两类真实错误。

        · 串味（mix）：多文档上下文里把别条文档的事实拼了进来；
        · 细节编造（p_fab）：实体答对了，细节却是模型"补"出来的，
          在任何检索文档里都找不到——这类幻觉引用看着完全正常，最难发现。
        """
        ctx = [d for d, _s in ranked_docs if d.get("did")][:3]
        if not ctx:
            return self.generate_native(q)
        top = ctx[0]
        d_top = top["d"]
        aspect = q["aspect"]
        cited = [d["id"] for d in ctx]

        p_fab = self.p_fab.get(q["lang"], 0.2)
        if self.rng.random() < p_fab:
            # 细节编造：实体保持正确，但内容取自另一条无关病害
            pool = [x for x in self.kb["diseases"] if x["id"] != d_top["id"]]
            d_use = self.rng.choice(pool)
            content = self._content(d_use, aspect, q["lang"])
            return Answer(d_top["id"], aspect, content, q["lang"], cited=cited, mode="rag-fab",
                          raw=self._render(q, d_top, aspect, content, cites=cited))

        if len(ctx) > 1 and self.rng.random() < self.mix:
            alt = ctx[self.rng.randint(1, len(ctx) - 1)]["d"]
            d_use = alt
        else:
            d_use = d_top
        content = self._content(d_use, aspect, q["lang"])
        return Answer(d_use["id"], aspect, content, q["lang"], cited=cited, mode="rag",
                      raw=self._render(q, d_use, aspect, content, cites=cited))

    # ------------------------------------------------------------ 渲染
    def _render(self, q, d, aspect, content, cites=None):
        if q["lang"] == "sw":
            head = {"symptom": "Dalili ni:", "control": "Hatua za kudhibiti ni:",
                    "pathogen": "Chanzo ni:"}[aspect]
            tail = " [chanzo: {}]".format(", ".join(cites)) if cites else ""
            return "{} {} (ugonjwa: {}){}".format(head, content, d["name_sw"], tail)
        head = {"symptom": "症状是：", "control": "防治措施是：", "pathogen": "病原是："}[aspect]
        tail = " [依据：{}]".format("、".join(cites)) if cites else ""
        return "{}{}（病害：{}）{}".format(head, content, d["name"], tail)


def is_faithful(answer, docs, checker_terms=None):
    """答案是否"被上下文支持"（用于事后诊断，不参与系统决策）。"""
    ids = {d.get("did") for d in docs if d.get("did")}
    return answer.did in ids
