# -*- coding: utf-8 -*-
"""评测：四个系统的端到端对比 + 事实校验器的检测能力分析。

四个系统（对应报告第 7 章的对比实验）：
  S1 原生 LLM          : 不检索，纯参数化记忆作答
  S2 普通单语 RAG      : BM25 检索中文文档 + 生成（把通用 RAG 直接搬到低资源语言）
  S3 本文检索          : 双语对比编码器 + 对比式重排（无事实校验）
  S4 本文完整          : S3 + 事实一致性校验分支（修正/拒答）

指标：
  * 检索侧：Recall@1 / Recall@3 / MRR@10
  * 生成侧：回答准确率、幻觉率、拒答率
  * 校验侧：把事实校验器当作"幻觉检测器"，量化它的检出率与误报率

数据划分：按病害 id 分成 dev / test 两半；重排过滤阈值与校验阈值只在 dev 上调，
最终数字全部在 test 上报告（避免"用测试集调参"）。
"""
import random

from .util import BM25, cosine, mrr, mean, recall_at_k, md_table
from .corpus import ASPECT_ZH


def split_questions(kb):
    dis = [d["id"] for d in kb["diseases"]]
    dis = sorted(dis)
    dev_dis = set(dis[0::2])
    dev, test = [], []
    for q in kb["questions"]:
        (dev if q["did"] in dev_dis else test).append(q)
    return dev, test


def _truth(q, kb):
    """答案的"金标准事实"：按提问语言取对应语言字段（跨语言时两端都可核验）。"""
    d = kb["fact_of"][q["did"]]
    zh_key = {"symptom": "symptom", "control": "control", "pathogen": "pathogen"}[q["aspect"]]
    sw_key = {"symptom": "symptom_sw", "control": "control_sw", "pathogen": "pathogen_sw"}[q["aspect"]]
    return d[sw_key] if q["lang"] == "sw" else d[zh_key]


def _is_correct(q, ans, kb):
    if ans is None:
        return False
    return ans.did == q["did"] and ans.aspect == q["aspect"] and \
        ans.content.strip() == _truth(q, kb).strip()


class Pipeline:
    """把四个系统封装成一个可复用的对象（便于 run_demo 里单条追问）。"""

    def __init__(self, kb, enc, reranker, llm, checker, retrieve_k=10, ctx_k=3):
        self.kb = kb
        self.enc = enc
        self.reranker = reranker
        self.llm = llm
        self.checker = checker
        self.docs = kb["docs"]
        self.retrieve_k = retrieve_k
        self.ctx_k = ctx_k
        self.doc_vec = {}
        for d in self.docs:
            self.doc_vec[d["id"]] = enc.encode(d["text"], d["lang"])
        self.bm25 = BM25(self.docs, lang="zh")

    # ---------------------------------------------------------- 检索
    def retrieve_dense(self, q):
        qv = self.enc.encode(q["text"], q["lang"])
        scored = [(cosine(qv, self.doc_vec[d["id"]]), i) for i, d in enumerate(self.docs)]
        scored.sort(key=lambda x: -x[0])
        return [(self.docs[i], s) for s, i in scored[:self.retrieve_k]]

    def retrieve_bm25(self, q):
        out = []
        for i, s in self.bm25.search(q["text"], topk=self.retrieve_k):
            out.append((self.docs[i], s))
        return out

    def retrieve_hybrid(self, q):
        """候选池 = 双语语义召回 ∪ 稀疏检索召回（两条通道互补，再交给重排器统一打分）。

        这一步很关键：低资源语言只有语义通道有效，中文则稀疏通道更准；
        直接把两路合起来，才能同时照顾高/低资源两种问句。
        """
        seen, out = set(), []
        for doc, s in self.retrieve_dense(q):
            if doc["id"] not in seen:
                seen.add(doc["id"])
                out.append((doc, s))
        bm = self.retrieve_bm25(q)
        maxb = max([s for _d, s in bm], default=1.0) or 1.0
        for doc, s in bm:
            if doc["id"] not in seen:
                seen.add(doc["id"])
                out.append((doc, s / maxb))   # 归一化到与余弦同量级
        return out

    def rank_ids(self, ranked):
        return [d["id"] for d, _ in ranked]

    # ---------------------------------------------------------- 四系统
    def s1_native(self, q):
        return dict(answer=self.llm.generate_native(q), docs=[], check=None)

    def s2_mono_rag(self, q):
        cands = self.retrieve_bm25(q)
        ans = self.llm.generate_rag(q, cands)
        return dict(answer=ans, docs=[d for d, _ in cands], check=None)

    def s3b_dense_only(self, q):
        """消融：只用对比编码器召回，不做对比重排。"""
        cands = self.retrieve_dense(q)[:self.ctx_k]
        ans = self.llm.generate_rag(q, cands)
        return dict(answer=ans, docs=[d for d, _ in cands], check=None)

    def s3_ours_retrieval(self, q):
        cands = self.retrieve_hybrid(q)
        ranked = self.reranker.rerank(q, cands, self.enc)
        kept = [(d, s) for d, s, _f in ranked if s >= self.reranker.threshold][:self.ctx_k]
        if not kept:
            kept = [(ranked[0][0], ranked[0][1])]
        ans = self.llm.generate_rag(q, kept)
        return dict(answer=ans, docs=[d for d, _ in kept], check=None)

    def s4_ours_full(self, q):
        cands = self.retrieve_hybrid(q)
        ranked = self.reranker.rerank(q, cands, self.enc)
        kept = [(d, s) for d, s, _f in ranked if s >= self.reranker.threshold][:self.ctx_k]
        if not kept:
            kept = [(ranked[0][0], ranked[0][1])]
        ans = self.llm.generate_rag(q, kept)
        chk = self.checker.check(q, ans, kept)
        final = chk["corrected"] if chk["action"] != "通过" else ans
        return dict(answer=final, docs=[d for d, _ in kept], check=chk, rejected=(chk["action"] == "拒答"))


def evaluate(pipeline, questions, kb, systems=None, with_retrieval_metrics=True):
    """跑评测，返回分系统 / 分语言的指标。"""
    systems = systems or [("S1 原生LLM", pipeline.s1_native),
                          ("S2 普通单语RAG", pipeline.s2_mono_rag),
                          ("S3 本文检索(无校验)", pipeline.s3_ours_retrieval),
                          ("S4 本文完整", pipeline.s4_ours_full)]
    rows, cases = [], []
    for name, fn in systems:
        for lang in ("zh", "sw"):
            sub = [q for q in questions if q["lang"] == lang]
            rec1 = rec3 = 0.0
            mrrs, correct, halluc, rejected, sups = [], 0, 0, 0, []
            det_tp = det_fp = det_fn = det_tn = 0
            for q in sub:
                out = fn(q)
                ans = out["answer"]
                ok = _is_correct(q, ans, kb)
                rej = bool(out.get("rejected"))
                if ok:
                    correct += 1
                elif not rej:
                    halluc += 1
                if rej:
                    rejected += 1
                # 检索指标
                if out["docs"]:
                    ids = [d["id"] for d in out["docs"]]
                    rec1 += recall_at_k(ids, q["gold_doc"], 1)
                    rec3 += recall_at_k(ids, q["gold_doc"], 3)
                    mrrs.append(mrr(ids, q["gold_doc"]))
                # 校验器当作幻觉检测器的表现
                chk = out.get("check")
                if chk is not None:
                    sups.append(chk["support"])
                    flagged = chk["action"] != "通过"
                    if flagged and not ok:
                        det_tp += 1
                    elif flagged and ok:
                        det_fp += 1
                    elif not flagged and ok:
                        det_tn += 1
                    else:
                        det_fn += 1
            n = max(1, len(sub))
            has_ret = bool(mrrs)
            rows.append(dict(
                system=name, lang=lang, n=len(sub),
                r1=(rec1 / n) if has_ret else None,
                r3=(rec3 / n) if has_ret else None,
                mrr=mean(mrrs) if has_ret else None,
                acc=correct / n,
                hall=halluc / n,
                rej=rejected / n,
                support=mean(sups) if sups else None,
                det_rate=(det_tp / (det_tp + det_fn)) if (det_tp + det_fn) else None,
                fa_rate=(det_fp / (det_fp + det_tn)) if (det_fp + det_tn) else None,
            ))
            if not cases and lang == "sw":
                for q in sub[:3]:
                    o = fn(q)
                    cases.append(dict(q=q["text"], lang=lang, system=name,
                                      answer=o["answer"].to_dict() if o["answer"] else None,
                                      docs=[d["id"] for d in o["docs"]],
                                      check=({k: v for k, v in o["check"].items() if k != "corrected"}
                                             if o.get("check") else None)))
    return rows, cases


def to_markdown(rows, title="基准结果"):
    out = ["## " + title, ""]
    for lang, label in (("zh", "中文（高资源语言）"), ("sw", "斯瓦希里语（低资源语言）")):
        sub = [r for r in rows if r["lang"] == lang]
        head = ["系统", "R@1", "R@3", "MRR", "回答准确率", "幻觉率", "拒答率", "平均支撑度"]
        body = []
        for r in sub:
            f = lambda v: "—" if v is None else "{:.3f}".format(v) if isinstance(v, float) else v
            body.append([r["system"], f(r["r1"]), f(r["r3"]), f(r["mrr"]),
                         "{:.3f}".format(r["acc"]), "{:.3f}".format(r["hall"]),
                         "{:.3f}".format(r["rej"]), f(r["support"])])
        out.append("### " + label)
        out.append(md_table(head, body))
        out.append("")
    det = [r for r in rows if r["det_rate"] is not None]
    if det:
        out.append("### 事实校验器作为幻觉检测器的表现")
        out.append(md_table(["系统", "语言", "检出率", "误报率"],
                            [[r["system"], r["lang"],
                              "—" if r["det_rate"] is None else "{:.3f}".format(r["det_rate"]),
                              "—" if r["fa_rate"] is None else "{:.3f}".format(r["fa_rate"])]
                             for r in det]))
        out.append("")
    return "\n".join(out)
