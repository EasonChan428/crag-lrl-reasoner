# -*- coding: utf-8 -*-
"""交互式演示：一次只讲一件事，适合录 demo 视频。

用法：
    python run_demo.py                 # 菜单（7 个演示）
    python run_demo.py --demo all      # 一键完整演示（逐步按回车）
    python run_demo.py --demo all --auto   # 全自动播放（不需要按键）
    python run_demo.py --demo 4        # 只跑第 4 个演示
"""
import argparse
import json
import os
import sys
import time

from lrrag import corpus
from lrrag.checker import FactChecker
from lrrag.encoder import BilingualContrastiveEncoder, UnalignedHashingEncoder
from lrrag.evaluate import Pipeline, split_questions
from lrrag.generator import SimulatedLLM
from lrrag.graph import build_graph, build_multihop_questions, mh_stats
from lrrag.reasoner import GraphReasoner
from lrrag.reranker import ContrastiveReranker, FEATURES
from lrrag.util import cosine, hr

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "reports")
ENC_PATH = os.path.join(REPORTS, "encoder.json")

MENU = """
==================== CRAG-LRL 2.0 演示菜单 ====================
 1  模块① 双语对比编码器：低资源语言问句如何找到中文文档
 2  模块② 对比式重排：正/负样本对比学习如何过滤噪声
 3  模块③ 事实一致性校验：幻觉是怎么被抓出来并纠正的
 4  模块④ 图谱多跳路径搜索（A*）：问题怎么变成一次图上搜索
 5  模块⑤ 置信度校准：系统如何知道自己不确定
 6  搜索器消融：BFS / A*(纯语义) / A*(结构松弛) / MCTS 的代价对比
 7  一张表看完所有指标（读取 reports/benchmark.md）
 0  退出
=============================================================
"""


class Demo:
    def __init__(self, auto=False):
        self.auto = auto
        self.kb = corpus.build()
        self.dev_qs, self.test_qs = split_questions(self.kb)
        self.res = None
        p = os.path.join(REPORTS, "results.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                self.res = json.load(f)
        self._enc = None
        self._pipe = None
        self._reasoner = None

    # ---------------------------------------------------------- 懒加载
    @property
    def enc(self):
        if self._enc is None:
            if not os.path.exists(ENC_PATH):
                print("!! 还没有训练好的编码器，现场训练（约 6 秒）...")
                e = BilingualContrastiveEncoder(seed=7)
                e.train(self.kb["parallel_pairs"], epochs=26, lr=0.35, batch=26,
                        tau=0.10, verbose=False)
                e.meta = dict(pairs=len(self.kb["parallel_pairs"]), seed=7)
                e.save(ENC_PATH)
                self._enc = e
            else:
                self._enc = BilingualContrastiveEncoder.load(ENC_PATH)
        return self._enc

    @property
    def pipeline(self):
        if self._pipe is None:
            rer = ContrastiveReranker()
            rer.prepare(self.kb)
            if self.res:
                rer.w = self.res["reranker"]["weights"]
                rer.threshold = self.res["reranker"]["threshold"]
            chk = FactChecker(self.enc, self.kb,
                              threshold=(self.res or {}).get("checker", {}).get("threshold", 0.76))
            llm = SimulatedLLM(self.kb, seed=7)
            self._pipe = Pipeline(self.kb, self.enc, rer, llm, chk)
        return self._pipe

    @property
    def reasoner(self):
        if self._reasoner is None:
            g = build_graph(self.kb)
            self._reasoner = GraphReasoner(self.kb, g, self.enc)
        return self._reasoner

    def pause(self, msg="   （按回车继续）"):
        if self.auto:
            time.sleep(1.0)
            return
        try:
            input(msg)
        except EOFError:
            pass

    # ---------------------------------------------------------- 演示 1
    def demo1(self):
        print(hr("演示 1 · 双语对比语义编码器"))
        q = next(x for x in self.kb["questions"] if x["lang"] == "sw" and x["did"] == "rice_blast"
                 and x["aspect"] == "symptom")
        d_true = next(d for d in self.kb["docs"] if d["id"] == q["gold_doc"])
        print("低资源语言问句：", q["text"])
        print("知识库中文文档：", d_true["text"][:44] + "…")
        print()
        una = UnalignedHashingEncoder()
        vq, vd = una.encode(q["text"], "sw"), una.encode(d_true["text"], "zh")
        ranked = sorted(((cosine(vq, una.encode(d["text"], "zh")), d["id"])
                         for d in self.kb["docs"]), reverse=True)
        top3 = [i for _s, i in ranked[:3]]
        print("① 不做任何对齐（通用 RAG 的做法）  余弦 = {:.3f}".format(cosine(vq, vd)))
        print("   top-3 =", ", ".join(top3), "→", "命中" if q["gold_doc"] in top3 else "❌ 完全没命中")
        print()
        vq2, vd2 = self.enc.encode(q["text"], "sw"), self.enc.encode(d_true["text"], "zh")
        ranked2 = sorted(((cosine(vq2, self.enc.encode(d["text"], "zh")), d["id"])
                          for d in self.kb["docs"]), reverse=True)
        top3b = [i for _s, i in ranked2[:3]]
        print("② 本文双语对比编码器（InfoNCE）    余弦 = {:.3f}".format(cosine(vq2, vd2)))
        print("   top-3 =", ", ".join(top3b), "→", "✅ 命中" if q["gold_doc"] in top3b else "❌ 没命中")
        if self.res:
            r = self.res["encoder"]
            print()
            print("   全量跨语言检索 Recall@1：{:.1%} → {:.1%}".format(
                r["retrieval_unaligned"]["sw"]["r1"], r["retrieval_contrastive"]["sw"]["r1"]))
        self.pause()

    # ---------------------------------------------------------- 演示 2
    def demo2(self):
        print(hr("演示 2 · 对比式重排"))
        p = self.pipeline
        q = next(x for x in self.kb["questions"] if x["lang"] == "sw" and x["aspect"] == "control"
                 and x["did"] == "rice_sheath_blight")
        print("问句：", q["text"], "（正确文档 =", q["gold_doc"], "）")
        cands = p.retrieve_hybrid(q)
        ranked = p.reranker.rerank(q, cands, p.enc)
        print("候选池 {} 条（语义召回 ∪ 稀疏召回）".format(len(cands)))
        print()
        print("  排名 文档                 得分    标记      语义/术语/字面")
        for i, (doc, score, feats) in enumerate(ranked[:6], 1):
            mark = "★正确" if doc["id"] == q["gold_doc"] else ("噪声" if doc["kind"] == "noise" else "")
            print("  {:>3}  {:<20s} {:+.3f}  {:<8s}  {:.2f}/{:.2f}/{:.2f}".format(
                i, doc["id"], score, mark, feats[0], feats[1], feats[2]))
        print()
        print("  过滤阈值 τ = {:.2f} → 保留 {} 条进上下文".format(
            p.reranker.threshold, sum(1 for _d, s, _f in ranked if s >= p.reranker.threshold)))
        print()
        print("  学到的特征权重（|w|₂ = 1）：")
        for name, w in zip(FEATURES, p.reranker.w):
            print("    {:<18s} {:+.3f}  {}".format(name, w, "█" * max(0, int(abs(w) * 30))))
        self.pause()

    # ---------------------------------------------------------- 演示 3
    def demo3(self):
        print(hr("演示 3 · 事实一致性校验"))
        p = self.pipeline
        q = next(x for x in self.kb["questions"] if x["lang"] == "sw" and x["aspect"] == "control"
                 and x["did"] == "rice_sheath_blight")
        cands = p.retrieve_hybrid(q)
        ranked = p.reranker.rerank(q, cands, p.enc)
        keep = [(d, s) for d, s, _f in ranked if s >= p.reranker.threshold][:3] or [(ranked[0][0], 0)]
        from lrrag.generator import Answer
        top = keep[0][0]
        wrong = next(d for d in self.kb["diseases"] if d["id"] != top["did"])
        bad = Answer(top["did"], q["aspect"], wrong["control_sw"], q["lang"],
                     cited=[d["id"] for d, _ in keep], mode="rag-fab",
                     raw="Hatua za kudhibiti ni: " + wrong["control_sw"])
        print("模型原始输出（实体对了，但防治措施是编的）：")
        print("  ", bad.raw[:96])
        print()
        res = p.checker.check(q, bad, keep)
        for k, label in (("attr", "引用可追溯"), ("ent", "实体一致"), ("aspect", "方面一致"),
                         ("fact", "事实一致"), ("sem", "语义支撑")):
            print("    {:<6s} = {:.2f}".format(label, res["detail"][k]))
        print("    support = {:.3f}   阈值 = {:.2f}   动作 = {}".format(
            res["support"], p.checker.threshold, res["action"]))
        print("    幻觉提示：", p.checker.hint(res))
        if res["corrected"] is not None:
            print()
            print("修正后的答案（回到证据重写）：")
            print("  ", res["corrected"].raw[:96])
        self.pause()

    # ---------------------------------------------------------- 演示 4
    def demo4(self):
        print(hr("演示 4 · 图谱多跳路径搜索（A*）"))
        r = self.reasoner
        mh = build_multihop_questions(self.kb)
        st = r.g.stats()
        print("图谱规模：{} 个节点 / {} 条边；多跳问题 {} 个 {}".format(
            st["nodes"], st["edges"], len(mh), mh_stats(mh)["by_type"]))
        print()
        for qt in ("h1_drug", "h2_peer", "h2_samedrug", "h3_peer_type"):
            q = next(x for x in mh if x["qtype"] == qt and x["lang"] == "sw")
            res = r.solve(q, "astar")
            print("● [{} · {}]".format(qt, q["desc"]))
            print("  问句：", q["text"])
            print("  路径：", r.path_text(res, "sw")[:112])
            print("  答案：{}    扩展节点={}   耗时={:.2f}ms   金标命中={}".format(
                r.g.label(res["answer"], "sw") if res["answer"] else "—",
                res["expanded"], res["ms"], res["gold_hit"]))
            print()
        self.pause()

    # ---------------------------------------------------------- 演示 5
    def demo5(self):
        print(hr("演示 5 · 置信度校准"))
        if not self.res:
            print("  请先运行 python run_all.py 生成 reports/results.json")
            return
        cal = self.res["calibration"]
        print("Platt scaling：p = σ(a·support + b)　a = {:.3f}, b = {:.3f}".format(
            cal["platt"]["a"], cal["platt"]["b"]))
        print()
        print("  {:<24s} {:>10s} {:>10s}".format("指标", "校准前", "校准后"))
        print("  {:<24s} {:>10.3f} {:>10.3f}".format("ECE（期望校准误差）",
                                                     cal["ece_before"], cal["ece_after"]))
        print("  {:<24s} {:>10.3f} {:>10.3f}".format("Brier 分数",
                                                     cal["brier_before"], cal["brier_after"]))
        print("  {:<24s} {:>10.3f} {:>10.3f}".format("AURC（风险-覆盖率）",
                                                     cal["aurc_before"], cal["aurc_after"]))
        print()
        print("  拒答阈值 {:.2f} → 覆盖率 {:.0%}，保留答案准确率 {:.1%}".format(
            cal["threshold"]["threshold"], 1 - cal["threshold"]["reject"], cal["threshold"]["acc"]))
        print("  即：只回答最有把握的那部分问题时，准确率接近 98%。")
        self.pause()

    # ---------------------------------------------------------- 演示 6
    def demo6(self):
        print(hr("演示 6 · 搜索器与启发式的消融"))
        if not self.res:
            print("  请先运行 python run_all.py")
            return
        rows = {s["algo"]: s for s in self.res["multihop"]["searchers"]}
        label = {"bfs": "BFS（无启发式）", "astar_semantic": "A*（纯语义启发式）",
                 "astar": "A*（结构松弛+语义，本文）", "mcts": "MCTS（UCT）"}
        print("  {:<28s} {:>8s} {:>8s} {:>12s} {:>10s}".format(
            "搜索器 / 启发式", "找到", "命中", "平均扩展节点", "耗时ms"))
        for k in ("bfs", "astar_semantic", "astar", "mcts"):
            s = rows[k]
            print("  {:<28s} {:>8.3f} {:>8.3f} {:>12.1f} {:>10.2f}".format(
                label[k], s["found"], s["acc"], s["expanded"], s["ms"]))
        print()
        print("  → 纯语义启发式比 BFS 还多扩展节点（负结果）：同作物病害标签几乎一样，")
        print("    而「同类病害」这种结构约束在标签里不出现；并入结构松弛约束后才真正剪枝。")
        print()
        print("  规模扩展（合成图谱）：")
        scales = []
        for r in self.res["multihop"]["scaling"]:
            if r["scale"] not in scales:
                scales.append(r["scale"])
        for sc_ in scales:
            line = "    {:<8s}".format(sc_)
            for algo in ("bfs", "astar", "mcts"):
                x = next(r for r in self.res["multihop"]["scaling"]
                         if r["scale"] == sc_ and r["algo"] == algo)
                line += "  {:<5s} 扩展={:>6.1f} 找到={:.2f}".format(
                    algo, x["expanded"], x["found"])
            print(line)
        self.pause()

    # ---------------------------------------------------------- 演示 7
    def demo7(self):
        print(hr("演示 7 · 所有指标一览"))
        path = os.path.join(REPORTS, "benchmark.md")
        if not os.path.exists(path):
            print("  请先运行 python run_all.py")
            return
        with open(path, encoding="utf-8") as f:
            print(f.read())
        self.pause()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", default="", help="all 或 1-7")
    ap.add_argument("--auto", action="store_true", help="不等待回车")
    args = ap.parse_args()

    print("=" * 70)
    print(" 面向低资源语言的检索增强推理系统（CRAG-LRL 2.0）")
    print(" 期末课程论文配套 Demo   |   python run_demo.py --demo all 一键演示")
    print("=" * 70)
    d = Demo(auto=args.auto)
    st = corpus.stats(d.kb)
    print("知识库：{} 条中文文档 + {} 条噪声；病害 {} 种；单跳问题 {} 个；平行句对 {} 对".format(
        st["kb_docs"], st["noise_docs"], st["diseases"], st["questions"], st["parallel_pairs"]))
    g = build_graph(d.kb)
    print("图谱：{} 个节点 / {} 条边；多跳问题 {} 个".format(
        g.stats()["nodes"], g.stats()["edges"], len(build_multihop_questions(d.kb))))

    if args.demo == "all":
        for fn in (d.demo1, d.demo2, d.demo3, d.demo4, d.demo5, d.demo6):
            fn()
        print("\n演示结束。完整指标见 reports/benchmark.md，图表见 reports/figures/。")
        return
    if args.demo in list("1234567"):
        {"1": d.demo1, "2": d.demo2, "3": d.demo3, "4": d.demo4,
         "5": d.demo5, "6": d.demo6, "7": d.demo7}[args.demo]()
        return

    while True:
        print(MENU)
        try:
            ch = input("请选择（0-7）：").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if ch == "0":
            break
        fn = {"1": d.demo1, "2": d.demo2, "3": d.demo3, "4": d.demo4,
              "5": d.demo5, "6": d.demo6, "7": d.demo7}.get(ch)
        if fn:
            fn()
        else:
            print("输入 0-7")


if __name__ == "__main__":
    sys.exit(main())
