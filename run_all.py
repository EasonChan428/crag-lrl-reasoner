# -*- coding: utf-8 -*-
"""期末版一键实验：单跳 RAG + 图谱多跳推理 + 搜索器对比 + 规模扩展 + 置信度校准。

用法：
    python run_all.py                 # 全流程（约 2 分钟）
    python run_all.py --retrain       # 强制重训编码器
    python run_all.py --quick         # 少训几轮，快速验证链路

输出：
    reports/results.json     全部指标（机器可读）
    reports/benchmark.md     指标表（人可读）
    reports/figures/*.png    论文配图
"""
import argparse
import json
import os
import sys
import time

from lrrag import corpus, evaluate2
from lrrag.calibration import PlattCalibrator
from lrrag.checker import FactChecker
from lrrag.encoder import BilingualContrastiveEncoder, UnalignedHashingEncoder
from lrrag.evaluate import Pipeline, evaluate, split_questions, to_markdown, _is_correct
from lrrag.generator import SimulatedLLM
from lrrag.graph import build_graph, build_multihop_questions, mh_stats
from lrrag.reasoner import GraphReasoner
from lrrag.reranker import ContrastiveReranker, FEATURES
from lrrag.util import cosine, mean, mrr, recall_at_k, hr

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "reports")
FIGS = os.path.join(REPORTS, "figures")
ENC_PATH = os.path.join(REPORTS, "encoder.json")

DEV_DISEASES = set()


# ------------------------------------------------------------------ 检索评测
def retrieval_metrics(kb, enc, questions):
    docs = kb["docs"]
    vecs = {d["id"]: enc.encode(d["text"], d["lang"]) for d in docs}
    out = {}
    for lang in ("zh", "sw"):
        sub = [q for q in questions if q["lang"] == lang]
        r1 = r3 = 0.0
        mrrs = []
        for q in sub:
            qv = enc.encode(q["text"], q["lang"])
            scored = sorted(((cosine(qv, vecs[d["id"]]), d["id"]) for d in docs), reverse=True)
            ids = [i for _, i in scored]
            r1 += recall_at_k(ids, q["gold_doc"], 1)
            r3 += recall_at_k(ids, q["gold_doc"], 3)
            mrrs.append(mrr(ids, q["gold_doc"]))
        n = max(1, len(sub))
        out[lang] = dict(r1=r1 / n, r3=r3 / n, mrr=mean(mrrs), n=len(sub))
    return out


def build_reranker_samples(pipeline, reranker, dev_qs, enc, topn=6, max_neg=4):
    samples = []
    cache = {}
    for q in dev_qs:
        cands = pipeline.retrieve_hybrid(q)[:topn]
        ranked = reranker.rerank(q, cands, enc, cache=cache)
        fpos, fnegs = None, []
        for doc, _s, feats in ranked:
            if doc["id"] == q["gold_doc"]:
                fpos = feats
            elif len(fnegs) < max_neg:
                fnegs.append(feats)
        if fpos is None or not fnegs:
            continue
        samples.append((fpos, fnegs))
    return samples


def tune_rerank_threshold(pipeline, reranker, dev_qs, enc):
    def objective(th):
        r1 = 0.0
        kept = noise_kept = 0
        for q in dev_qs:
            cands = pipeline.retrieve_hybrid(q)
            ranked = reranker.rerank(q, cands, enc)
            keep = [(d, s) for d, s, _f in ranked if s >= th][:3]
            if not keep:
                keep = [(ranked[0][0], ranked[0][1])]
            ids = [d["id"] for d, _ in keep]
            r1 += 1.0 if q["gold_doc"] in ids[:1] else 0.0
            kept += len(keep)
            noise_kept += sum(1 for d, _ in keep if d["kind"] == "noise")
        n = max(1, len(dev_qs))
        return 0.7 * (r1 / n) + 0.3 * (1.0 - noise_kept / max(1, kept))
    grid = [round(-0.30 + 0.02 * i, 3) for i in range(75)]
    curve, best = [], (grid[0], -1.0)
    for th in grid:
        v = objective(th)
        curve.append((th, v))
        if v > best[1]:
            best = (th, v)
    return best[0], curve


def tune_checker_threshold(pipeline, checker, llm, dev_qs, kb, enc):
    scored = []
    for q in dev_qs:
        cands = pipeline.retrieve_hybrid(q)
        ranked = pipeline.reranker.rerank(q, cands, enc)
        keep = [(d, s) for d, s, _f in ranked if s >= pipeline.reranker.threshold][:3]
        if not keep:
            keep = [(ranked[0][0], ranked[0][1])]
        ans = llm.generate_rag(q, keep)
        chk = checker.check(q, ans, keep)
        scored.append((chk["support"], _is_correct(q, ans, kb)))
    grid = [round(0.10 + 0.03 * i, 2) for i in range(29)]
    curve, best = [], (grid[0], -1.0)
    for th in grid:
        tp = fp = fn = tn = 0
        for sup, ok in scored:
            flagged = sup < th
            if flagged and not ok:
                tp += 1
            elif flagged and ok:
                fp += 1
            elif not flagged and ok:
                tn += 1
            else:
                fn += 1
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        curve.append((th, f1, prec, rec))
        if f1 > best[1]:
            best = (th, f1)
    return best[0], curve


def split_multihop(mh):
    dev, test = [], []
    for q in mh:
        (dev if q["did"] in DEV_DISEASES else test).append(q)
    return dev, test


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    os.makedirs(FIGS, exist_ok=True)
    t_start = time.time()

    print(hr("1/8 构建双语知识库与知识图谱"))
    kb = corpus.build()
    st = corpus.stats(kb)
    g = build_graph(kb)
    gs = g.stats()
    print("  可检索文档 {} 条（病害 {} + 噪声 {}），病害 {} 种，问题 {} 个，平行句对 {} 对".format(
        st["kb_docs"] + st["noise_docs"], st["kb_docs"], st["noise_docs"],
        st["diseases"], st["questions"], st["parallel_pairs"]))
    print("  图谱：{} 个节点 / {} 条边 {}".format(gs["nodes"], gs["edges"], gs["by_type"]))
    dev_qs, test_qs = split_questions(kb)
    global DEV_DISEASES
    DEV_DISEASES = {q["did"] for q in dev_qs}
    mh = build_multihop_questions(kb)
    mh_dev, mh_test = split_multihop(mh)
    print("  多跳问题 {} 个 {}；dev {} / test {}".format(
        len(mh), mh_stats(mh)["by_type"], len(mh_dev), len(mh_test)))

    print(hr("2/8 模块① 双语对比语义编码器"))
    need_train = args.retrain or args.quick or not os.path.exists(ENC_PATH)
    enc = None
    if not need_train:
        enc = BilingualContrastiveEncoder.load(ENC_PATH)
        if enc.meta.get("pairs") != len(kb["parallel_pairs"]):
            print("  语料规模已变化（缓存 {} 对 → 现在 {} 对），重新训练".format(
                enc.meta.get("pairs"), len(kb["parallel_pairs"])))
            need_train = True
    if need_train:
        enc = BilingualContrastiveEncoder(seed=args.seed)
        t0 = time.time()
        enc.train(kb["parallel_pairs"], epochs=(12 if args.quick else 26),
                  lr=0.35, batch=26, tau=0.10, seed=args.seed)
        enc.meta = dict(pairs=len(kb["parallel_pairs"]), seed=args.seed)
        print("  训练耗时 {:.1f}s".format(time.time() - t0))
        enc.save(ENC_PATH)
    else:
        print("  复用已训练模型:", ENC_PATH)

    una = UnalignedHashingEncoder()
    ret_before = retrieval_metrics(kb, una, kb["questions"])
    ret_after = retrieval_metrics(kb, enc, kb["questions"])
    print("  未对齐   zh R@1={:.3f}  sw R@1={:.3f}".format(
        ret_before["zh"]["r1"], ret_before["sw"]["r1"]))
    print("  对比编码器 zh R@1={:.3f}  sw R@1={:.3f}".format(
        ret_after["zh"]["r1"], ret_after["sw"]["r1"]))

    print(hr("3/8 模块② 对比式重排器"))
    llm = SimulatedLLM(kb, seed=args.seed)
    checker = FactChecker(enc, kb, threshold=0.55)
    reranker = ContrastiveReranker()
    reranker.prepare(kb)
    pipeline = Pipeline(kb, enc, reranker, llm, checker)
    samples = build_reranker_samples(pipeline, reranker, dev_qs, enc)
    reranker.fit(samples, verbose=False)
    th, curve = tune_rerank_threshold(pipeline, reranker, dev_qs, enc)
    reranker.threshold = th
    print("  对比样本 {} 组，dev 选出 τ = {:.2f}".format(len(samples), th))

    print(hr("4/8 模块③ 事实一致性校验阈值"))
    cth, ccurve = tune_checker_threshold(pipeline, checker, llm, dev_qs, kb, enc)
    checker.threshold = cth
    print("  dev 选出校验阈值 = {:.2f}".format(cth))

    print(hr("5/8 单跳任务：五系统端到端评测（test 集）"))

    def sys_list(p):
        return [("S1 原生LLM", p.s1_native),
                ("S2 普通单语RAG", p.s2_mono_rag),
                ("S3 编码器检索(无重排)", p.s3b_dense_only),
                ("S4 本文检索(含重排)", p.s3_ours_retrieval),
                ("S5 本文完整(含校验)", p.s4_ours_full)]

    rows, cases = evaluate(pipeline, test_qs, kb, systems=sys_list(pipeline))
    for r in rows:
        if r["r1"] is not None:
            print("  {:<20s} {:<3s} R@1={:.3f} 准确率={:.3f} 幻觉率={:.3f} 拒答率={:.3f}".format(
                r["system"], r["lang"], r["r1"], r["acc"], r["hall"], r["rej"]))
        else:
            print("  {:<20s} {:<3s} 准确率={:.3f} 幻觉率={:.3f}".format(
                r["system"], r["lang"], r["acc"], r["hall"]))

    print(hr("6/8 模块④ 图谱多跳路径搜索（A* / MCTS / BFS）"))
    reasoner = GraphReasoner(kb, g, enc)
    mh_rows = evaluate2.multihop_eval(kb, g, enc, reasoner, pipeline, mh_test)
    for r in mh_rows:
        print("  {:<28s} {:<3s} 找到={:.3f} 命中={:.3f} 扩展={:.1f} 耗时={:.2f}ms".format(
            r["system"], r["lang"], r["found"], r["acc"], r["expanded"], r["ms"]))
    searchers = evaluate2.searcher_compare(reasoner, mh_test)
    for s in searchers:
        print("  搜索器 {:<5s} 找到={:.3f} 命中={:.3f} 平均扩展={:.1f} 耗时={:.2f}ms".format(
            s["algo"], s["found"], s["acc"], s["expanded"], s["ms"]))
    print("  规模扩展实验中 …")
    scaling = evaluate2.scaling_experiment(enc)
    seen = set()
    for row in scaling:
        if row["scale"] in (scaling[0]["scale"], scaling[-1]["scale"]):
            print("    {} (病害{}) {:<5s} 扩展={:.1f} 耗时={:.2f}ms".format(
                row["scale"], row["disease_count"], row["algo"], row["expanded"], row["ms"]))

    print(hr("7/8 模块⑤ 置信度校准"))

    def collect(qs):
        pairs = []
        for q in qs:
            out = pipeline.s4_ours_full(q)
            chk = out["check"]
            ok = _is_correct(q, out["answer"], kb) and not out.get("rejected")
            pairs.append((chk["support"], ok))
        return pairs

    dev_pairs = collect(dev_qs)
    test_pairs = collect(test_qs)
    cal = evaluate2.calibration_eval(dev_pairs, test_pairs, PlattCalibrator())
    print("  Platt: a={:.3f} b={:.3f}".format(cal["platt"]["a"], cal["platt"]["b"]))
    print("  ECE {:.3f} → {:.3f}   Brier {:.3f} → {:.3f}   AURC {:.3f} → {:.3f}".format(
        cal["ece_before"], cal["ece_after"], cal["brier_before"], cal["brier_after"],
        cal["aurc_before"], cal["aurc_after"]))
    print("  拒答阈值 {:.2f} → 覆盖率 {:.0%}、保留答案准确率 {:.3f}".format(
        cal["threshold"]["threshold"], 1 - cal["threshold"]["reject"], cal["threshold"]["acc"]))

    print(hr("8/8 写结果与图表"))
    result = dict(
        meta=dict(version="2.0.0", seed=args.seed, elapsed=round(time.time() - t_start, 1),
                  stats=st, graph=gs, dev=len(dev_qs), test=len(test_qs),
                  mh_total=len(mh), mh_dev=len(mh_dev), mh_test=len(mh_test),
                  mh_by_type=mh_stats(mh)["by_type"]),
        encoder=dict(history=enc.history, retrieval_unaligned=ret_before,
                     retrieval_contrastive=ret_after),
        reranker=dict(threshold=th, trace=reranker.trace, weights=reranker.w,
                      feature_names=list(FEATURES), curve=curve),
        checker=dict(threshold=cth, curve=ccurve),
        rows=rows, cases=cases,
        multihop=dict(rows=mh_rows, searchers=searchers, scaling=scaling),
        calibration=cal,
    )
    with open(os.path.join(REPORTS, "results.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    md = ["# 基准结果（test 集）", "",
          "> 由 `python run_all.py` 自动生成；耗时 {:.1f}s，seed={}。".format(
              time.time() - t_start, args.seed), "",
          to_markdown(rows, "一、单跳问答：五系统端到端对比（test 集）"), "",
          evaluate2.to_markdown(mh_rows, "二、多跳问答：图谱路径搜索 vs 基线（test 集）"), "",
          "## 三、三种搜索器对比（多跳 test 集）", "",
          "| 搜索器 | 找到路径 | 命中金标 | 平均扩展节点 | 平均耗时(ms) |",
          "| --- | --- | --- | --- | --- |"]
    for s in searchers:
        md.append("| {} | {:.3f} | {:.3f} | {:.1f} | {:.2f} |".format(
            s["algo"], s["found"], s["acc"], s["expanded"], s["ms"]))
    md += ["", "## 四、规模扩展实验（合成图谱）", "",
           "| 规模 | 病害数 | 节点数 | 搜索器 | 平均扩展节点 | 平均耗时(ms) | 找到率 |",
           "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in scaling:
        md.append("| {} | {} | {} | {} | {:.1f} | {:.2f} | {:.3f} |".format(
            row["scale"], row["disease_count"], row["nodes"], row["algo"],
            row["expanded"], row["ms"], row["found"]))
    md += ["", "## 五、置信度校准", "",
           "| 指标 | 校准前 | 校准后 |", "| --- | --- | --- |",
           "| ECE（越小越好） | {:.3f} | {:.3f} |".format(cal["ece_before"], cal["ece_after"]),
           "| Brier（越小越好） | {:.3f} | {:.3f} |".format(cal["brier_before"], cal["brier_after"]),
           "| AURC（越小越好） | {:.3f} | {:.3f} |".format(cal["aurc_before"], cal["aurc_after"]),
           "",
           "Platt 参数：a={:.3f}, b={:.3f}；拒答阈值 {:.2f} → 覆盖率 {:.0%}，保留答案准确率 {:.3f}".format(
               cal["platt"]["a"], cal["platt"]["b"], cal["threshold"]["threshold"],
               1 - cal["threshold"]["reject"], cal["threshold"]["acc"])]
    with open(os.path.join(REPORTS, "benchmark.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    try:
        import make_report_figures
        make_report_figures.main()
        print("  图表已生成到 reports/figures/")
    except Exception as e:
        print("  [警告] 图表生成失败（不影响指标）：{}".format(e))

    print(hr())
    print("全部完成，用时 {:.1f}s。结果见 reports/benchmark.md".format(time.time() - t_start))


if __name__ == "__main__":
    sys.exit(main())
