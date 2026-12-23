# -*- coding: utf-8 -*-
"""期末版评测：多跳推理、搜索器对比、规模扩展、置信度校准。"""
import random

from . import kgdata
from .calibration import brier, ece, pick_threshold, risk_coverage
from .graph import KnowledgeGraph, REL_COST, build_graph
from .reasoner import GraphReasoner
from .util import mean, md_table


# ------------------------------------------------------ 多跳任务的基线系统
def native_multihop(mhq, kb, rng):
    """S1（无检索、无图）：凭"印象"报一个目标类型的节点——相当于瞎猜。"""
    pool = {"chem": [c[0] for c in kgdata.CHEMICALS], "ptype": list(kgdata.TYPE_LABELS),
            "disease": [d["id"] for d in kb["diseases"]]}[mhq["goal_type"]]
    pick = rng.choice(pool)
    node = "{}:{}".format(mhq["goal_type"], pick)
    return dict(answer=node, found=True, gold_hit=node in set(mhq["gold"]),
                expanded=0, ms=0.0, algo="native", nodes=[node], rels=[])


def rag_multihop(mhq, pipeline, kb):
    """S2/S4/S5（只有检索、没有图）：检索到文档后，只能读文档里的属性，走不了多跳。"""
    facts = {d["id"]: d for d in kb["diseases"]}
    cands = pipeline.retrieve_hybrid(mhq if "text" in mhq else mhq)
    ranked = pipeline.reranker.rerank(mhq, cands, pipeline.enc)
    top = ranked[0][0]
    did = top.get("did")
    if not did:
        return dict(answer=None, found=False, gold_hit=False, expanded=1, ms=0.0,
                    algo="rag", nodes=[], rels=[])
    d = facts[did]
    if mhq["goal_type"] == "ptype":
        node = "ptype:" + kgdata.pathogen_type(d)
    elif mhq["goal_type"] == "disease":
        node = "disease:" + did           # 只能把检索到的病害本身当作答案
    else:
        ch = kgdata.chemicals_of(did)
        node = "chem:" + ch[0] if ch else None
    return dict(answer=node, found=node is not None,
                gold_hit=bool(node and node in set(mhq["gold"])),
                expanded=1, ms=0.0, algo="rag", nodes=[node] if node else [], rels=[])


# ------------------------------------------------------------ 多跳端到端评测
def multihop_eval(kb, g, enc, reasoner, pipeline, mhq_test, algo="astar", seed=7):
    rng = random.Random(seed)
    systems = [
        ("S1 原生LLM（无检索无图）", lambda q: native_multihop(q, kb, rng)),
        ("S2 普通单语RAG", lambda q: rag_multihop(q, pipeline, kb)),
        ("S6 本文：图谱A*路径搜索", lambda q: reasoner.solve(q, "astar")),
        ("S7 本文：图谱MCTS路径搜索", lambda q: reasoner.solve(q, "mcts")),
    ]
    rows = []
    for name, fn in systems:
        for lang in ("zh", "sw"):
            sub = [q for q in mhq_test if q["lang"] == lang]
            hit = found = 0
            exp_sum = 0.0
            ms_sum = 0.0
            for q in sub:
                res = fn(q)
                found += 1 if res.get("found") else 0
                hit += 1 if res.get("gold_hit") else 0
                exp_sum += res.get("expanded", 0)
                ms_sum += res.get("ms", 0.0)
            n = max(1, len(sub))
            rows.append(dict(system=name, lang=lang, n=len(sub),
                             found=found / n, acc=hit / n,
                             expanded=exp_sum / n, ms=ms_sum / n))
    return rows


# ------------------------------------------------------------ 搜索器对比
def searcher_compare(reasoner, mhq_test):
    """三种搜索器 + 两种启发式设计的消融。"""
    rows = []
    configs = [("bfs", "bfs", None), ("astar", "astar", "semantic"),
               ("astar", "astar", "structural"), ("mcts", "mcts", "structural")]
    for algo, a, heur in configs:
        hit = found = 0
        exp_sum = 0.0
        ms_sum = 0.0
        by_type = {}
        for q in mhq_test:
            res = reasoner.solve(q, a, heuristic=heur) if heur else reasoner.solve(q, a)
            found += 1 if res["found"] else 0
            hit += 1 if res["gold_hit"] else 0
            exp_sum += res["expanded"]
            ms_sum += res["ms"]
            t = by_type.setdefault(q["qtype"], [0, 0])
            t[0] += 1
            t[1] += 1 if res["gold_hit"] else 0
        n = max(1, len(mhq_test))
        name = algo if heur in (None, "structural") else "astar_semantic"
        if algo == "astar" and heur == "structural":
            name = "astar"
        rows.append(dict(algo=name, heuristic=heur or "-", found=found / n, acc=hit / n,
                         expanded=exp_sum / n, ms=ms_sum / n,
                         by_type={k: v[1] / v[0] for k, v in by_type.items()}))
    return rows


# ------------------------------------------------------------ 规模扩展实验
def synthetic_graph(n_crops, diseases_per_crop, seed=11):
    """合成"作物—病害—病原—类型—症状类别—药剂"图谱，用于规模扩展实验。

    节点标签沿用真实语料的词表（作物名 + 症状类别 + 病原类型），
    这样编码器给出的语义启发式仍然有意义，A* 的剪枝能力才能被真实体现。
    """
    rng = random.Random(seed)
    crops = [("作物C{}".format(i), "zana{}".format(i)) for i in range(n_crops)]
    g = KnowledgeGraph()
    kinds = list(kgdata.KIND_LABELS)
    types = list(kgdata.TYPE_LABELS)
    chems = [c[0] for c in kgdata.CHEMICALS]
    for czi, csw in crops:
        g.add_node("crop:" + czi, "crop", czi, csw)
        for j in range(diseases_per_crop):
            did = "{}_{}".format(czi, j)
            kind = kinds[rng.randrange(len(kinds))]
            ptype = types[rng.randrange(len(types))]
            kzh, ksw = kgdata.KIND_LABELS[kind]
            tzh, tsw = kgdata.TYPE_LABELS[ptype]
            g.add_node("disease:" + did, "disease",
                       "{}病害{}号".format(czi, j),
                       "ugonjwa wa {} namba {}".format(csw, j))
            g.add_node("pathogen:" + did, "pathogen", "病原" + did, "vimelea " + did)
            g.add_node("ptype:" + ptype, "ptype", tzh, tsw)
            g.add_node("kind:" + kind, "kind", kzh, ksw)
            g.add_edge("crop:" + czi, "susceptible_to", "disease:" + did, REL_COST["susceptible_to"])
            g.add_edge("disease:" + did, "caused_by", "pathogen:" + did, REL_COST["caused_by"])
            g.add_edge("pathogen:" + did, "belongs_to", "ptype:" + ptype, REL_COST["belongs_to"])
            g.add_edge("disease:" + did, "shows", "kind:" + kind, REL_COST["shows"])
            for _ in range(1 if rng.random() < 0.7 else 2):
                ch = chems[rng.randrange(len(chems))]
                g.add_node("chem:" + ch, "chem", kgdata.CHEM_BY_ID[ch][1], kgdata.CHEM_BY_ID[ch][2])
                g.add_edge("disease:" + did, "controlled_by", "chem:" + ch, REL_COST["controlled_by"])
    # 同作物同类互为难混
    for czi, _csw in crops:
        ids = [n for n in g.nodes if n.startswith("disease:" + czi + "_")]
        for a in ids:
            for b in ids:
                if a != b:
                    g.add_edge(a, "confusable_with", b, REL_COST["confusable_with"])
    return g


def scaling_experiment(enc, sizes=((4, 5), (10, 6), (20, 8), (40, 10)), seed=11):
    """图规模增大时，三种搜索器的扩展节点数/耗时怎么变。"""
    from .pathsearch import Query, astar, bfs, make_heuristic, mcts
    rows = []
    for n_crops, per_crop in sizes:
        g = synthetic_graph(n_crops, per_crop, seed=seed)
        rng = random.Random(seed)
        diseases = [n for n in g.nodes if n.startswith("disease:")]
        # 每个规模抽 12 个"有解的"同作物同类病害问题（无解的题会让两种搜索都穷举全图，干扰对比）
        qs = []
        tries = 0
        while len(qs) < 12 and tries < 400:
            tries += 1
            d = diseases[rng.randrange(len(diseases))]
            crop = [nb for r, nb, _c in g.neighbors(d, {"susceptible_to"}, backward=True)][0]
            kind = [nb for r, nb, _c in g.neighbors(d, {"shows"})][0]

            def test(nodes, node, d=d, crop=crop, kind=kind, g=g):
                if not node.startswith("disease:") or node == d:
                    return False
                c = [nb for r, nb, _c in g.neighbors(node, {"susceptible_to"}, backward=True)]
                k = [nb for r, nb, _c in g.neighbors(node, {"shows"})]
                return bool(c and k and c[0] == crop and k[0] == kind)

            peers = [nb for _r, nb, _c in g.neighbors(d, {"confusable_with"})]
            if not any(test((d,), nb) for nb in peers):
                continue
            text = "与{}症状同类的另一种病害是什么？".format(g.label(d, "zh"))
            qs.append(Query(text=text, lang="zh", start=d, goal_type="disease",
                            rels={"confusable_with", "susceptible_to", "shows"},
                            goal_test=test, max_hops=3, qtype="scale"))
        h = None
        def node_text(nid, g=g):
            parts = [g.label(nid, "zh")]
            if nid.startswith("disease:"):
                parts += [g.label(nb, "zh") for _r, nb, _c in g.neighbors(nid, {"shows"})]
                parts += [g.label(nb, "zh")
                          for _r, nb, _c in g.neighbors(nid, {"susceptible_to"}, backward=True)]
            return " ".join(p for p in parts if p)
        stat = dict(nodes=len(g.nodes), edges=sum(len(v) for v in g.edges.values()),
                    diseases=len(diseases))
        for name in ("bfs", "astar", "mcts"):
            exp = 0.0
            ms = 0.0
            ok = 0
            for q in qs:
                relaxed = q.goal_test
                hq = make_heuristic(g, enc, q.text + " " + node_text(q.start), "zh", {},
                                    node_text=node_text,
                                    relaxed=(lambda n, q=q: q.goal_test((q.start,), n)))
                if name == "bfs":
                    res = bfs(g, q)
                elif name == "astar":
                    res = astar(g, q, hq)
                else:
                    res = mcts(g, q, hq, iters=120)
                exp += res["expanded"]
                ms += res["ms"]
                ok += 1 if res["found"] else 0
            n = max(1, len(qs))
            rows.append(dict(scale="{}×{}".format(n_crops, per_crop), disease_count=len(diseases),
                             algo=name, expanded=exp / n, ms=ms / n, found=ok / n, **stat))
    return rows


# ------------------------------------------------------- 置信度校准实验
def calibration_eval(dev_pairs, test_pairs, calibrator):
    """dev_pairs/test_pairs: [(support_score, is_correct), ...]"""
    dev_s = [p[0] for p in dev_pairs]
    dev_y = [1 if p[1] else 0 for p in dev_pairs]
    calibrator.fit(dev_s, dev_y)
    test_s = [p[0] for p in test_pairs]
    test_y = [1 if p[1] else 0 for p in test_pairs]
    raw = test_s
    cal = calibrator.transform(test_s)
    e_raw, det_raw = ece(raw, test_y)
    e_cal, det_cal = ece(cal, test_y)
    rc_raw = risk_coverage(raw, test_y)
    rc_cal = risk_coverage(cal, test_y)
    th = pick_threshold(cal, test_y)
    return dict(
        platt=calibrator.state(),
        ece_before=e_raw, ece_after=e_cal,
        brier_before=brier(raw, test_y), brier_after=brier(cal, test_y),
        aurc_before=rc_raw["aurc"], aurc_after=rc_cal["aurc"],
        reliability_before=det_raw, reliability_after=det_cal,
        risk_coverage_raw=rc_raw["points"], risk_coverage_cal=rc_cal["points"],
        threshold=th,
    )


def to_markdown(rows, title):
    out = ["## " + title, ""]
    heads = ["系统", "语言", "样本数", "找到路径", "回答准确率", "平均扩展节点", "平均耗时ms"]
    body = [[r["system"], r["lang"], r["n"], "{:.3f}".format(r["found"]),
             "{:.3f}".format(r["acc"]), "{:.1f}".format(r["expanded"]), "{:.2f}".format(r["ms"])]
            for r in rows]
    out.append(md_table(heads, body))
    out.append("")
    return "\n".join(out)
