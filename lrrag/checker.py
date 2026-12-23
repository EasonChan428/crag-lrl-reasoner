# -*- coding: utf-8 -*-
"""模块③：事实一致性校验分支（Factual Consistency Checker, FCC）。

它不看"答案像不像话"，而是回答四个更硬的问题：
  ① 引用可追溯性：答案有没有落在检索到的文档上？（attribution）
  ② 实体一致性：问题问的病害，和答案说的病害是不是同一个？（跨语言靠双语术语表对齐）
  ③ 方面一致性：问的是"防治"，答案给的是不是"防治"？（aspect drift）
  ④ 语义支撑度：答案与参考文本的语义相似度够不够？（用共享空间余弦 + 字面重合双指标）

四项加权得到 support ∈ [0,1]。低于阈值时不是简单丢弃，而是**回到证据重写**：
用得分最高的文档把答案重建成"可追溯版本"；连一条可用文档都没有时明确拒答。
这样"幻觉提示 → 修正输出"就形成了一个可测量、可复现的闭环。
"""
import difflib

from .util import cosine, normalize, tokenize

ASPECT_ZH = {"symptom": "症状", "control": "防治", "pathogen": "病原"}
FIELD = {"symptom": ("symptom", "symptom_sw"),
         "control": ("control", "control_sw"),
         "pathogen": ("pathogen", "pathogen_sw")}


def text_sim(a, b, lang="zh"):
    """字面相似度：difflib 比例 + token 重合，取较大者（对中文短句较稳）。"""
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return 0.0
    r = difflib.SequenceMatcher(None, a, b).ratio()
    ta, tb = set(tokenize(a, lang)), set(tokenize(b, lang))
    if ta and tb:
        j = len(ta & tb) / len(ta | tb)
        r = max(r, j)
    return r


class FactChecker:
    def __init__(self, encoder, kb, threshold=0.55, w=None):
        self.enc = encoder
        self.kb = kb
        self.threshold = threshold
        # 四项权重：引用/实体 0.30 + 方面 0.10 + 事实一致 0.40 + 语义 0.20
        self.w = w or dict(attr=0.30, aspect=0.10, fact=0.40, sem=0.20)
        self.zh2sw = {}
        for zh, sw in kb["terms"]:
            self.zh2sw[normalize(zh)] = normalize(sw)

    # -------------------------------------------------------------- 工具
    def _asked_disease(self, q):
        for d in self.kb["diseases"]:
            if d["id"] == q["did"]:
                return d
        return None

    def _answer_name(self, answer):
        for d in self.kb["diseases"]:
            if d["id"] == answer.did:
                return d
        return None

    # -------------------------------------------------------------- 主流程
    def check(self, q, answer, ranked_docs):
        """返回 dict(support, issues, action, corrected, detail)。"""
        docs = [d for d, _s in ranked_docs][:5]
        doc_by_id = {d["id"]: d for d in docs if d.get("did")}
        issues = []

        # ① 引用可追溯性
        cited_ids = [c for c in answer.cited if c in doc_by_id]
        attr = 1.0 if cited_ids else 0.0
        if not cited_ids:
            issues.append("引用缺失：答案没有指向任何检索到的文档，属于无依据生成")

        # ② 实体一致性（跨语言用术语表对齐）
        asked = self._asked_disease(q)
        given = self._answer_name(answer)
        ent = 1.0
        if asked and given and asked["id"] != given["id"]:
            ent = 0.0
            issues.append("实体冲突：问题问的是《{}》，答案答的是《{}》".format(
                asked["name"], given["name"]))

        # ③ 方面一致性
        asp = 1.0 if answer.aspect == q["aspect"] else 0.0
        if asp == 0.0:
            issues.append("方面错位：问的是{}，答的是{}".format(
                ASPECT_ZH[q["aspect"]], ASPECT_ZH.get(answer.aspect, answer.aspect)))

        # ④ 事实级一致性 + 语义支撑度
        fact = 0.0
        sem = 0.0
        best_doc = None
        for did in ([answer.did] if answer.did in doc_by_id else list(doc_by_id)):
            doc = doc_by_id[did]
            zh_key, sw_key = FIELD[answer.aspect]
            ref = doc["d"][sw_key] if answer.lang == "sw" else doc["d"][zh_key]
            f = text_sim(answer.content, ref, answer.lang)
            s = cosine(self.enc.encode(answer.content, answer.lang),
                       self.enc.encode(doc["text"], doc["lang"]))
            if f + s > fact + sem:
                fact, sem, best_doc = f, s, doc
        if fact < 0.5:
            issues.append("事实不一致：答案细节与参考文本重合度仅 {:.2f}".format(fact))
        if sem < 0.35:
            issues.append("语义支撑不足：答案与参考文本语义余弦仅 {:.2f}".format(sem))

        support = (self.w["attr"] * attr + self.w["fact"] * fact
                   + self.w["sem"] * sem + self.w["aspect"] * asp) * (1.0 if ent > 0 else 0.35)

        detail = dict(attr=attr, ent=ent, aspect=asp, fact=fact, sem=sem)

        # ---------------------------------------------------- 决定动作
        if support >= self.threshold:
            return dict(support=support, issues=issues, action="通过",
                        corrected=answer, detail=detail)

        # 修正：回到最可信的那条文档重建答案
        if docs:
            top = docs[0]
            correct_issues = 0
            if top.get("did"):
                d = top["d"]
                zh_key, sw_key = FIELD[q["aspect"]]
                content = d[sw_key] if q["lang"] == "sw" else d[zh_key]
                from .generator import Answer
                fixed = Answer(d["id"], q["aspect"], content, q["lang"],
                               cited=[top["id"]], mode="corrected",
                               raw="（已按检索证据重写）" + content)
                return dict(support=support, issues=issues, action="修正",
                            corrected=fixed, detail=detail)
        return dict(support=support, issues=issues, action="拒答", corrected=None, detail=detail)

    def hint(self, result):
        """生成给用户看的幻觉提示。"""
        if result["action"] == "通过":
            return "事实一致性校验：通过（支撑度 {:.2f}）".format(result["support"])
        head = "事实一致性校验：发现 {} 处问题，已{}".format(
            len(result["issues"]), result["action"])
        return head + "：" + "；".join(result["issues"])
