# -*- coding: utf-8 -*-
"""模块④ 的数据底座：双语知识图谱（Knowledge Graph）。

为什么要在 RAG 之上再加一个图？
  报告五里的 CRAG-LRL 只会"检索一段文档再作答"，它能回答"稻瘟病有什么症状"，
  但回答不了"与稻瘟病同作物、症状同类的另一种病害是什么"——这需要把
  "作物—病害—病原—症状类别—药剂"之间的关系显式建出来，**在图上走 2—3 跳**。
  这正是老师建议里说的"知识图谱多跳推理"。

图谱规模（由 corpus.py 的 24 条病害知识自动构建，无手工冗余）：
  节点：作物 16、病害 24、病原 24、病原类型 4、症状类别 5、药剂 14
  边  ：易感 24、病原 24、类型 24、症状 24、防治 15、易混若干

双语：每个节点都带中文标签与斯瓦希里语标签，这样低资源语言问句
     可以直接在图上做路径搜索，不需要先把问题翻译成中文。
"""
from collections import defaultdict

from . import kgdata


class KnowledgeGraph:
    def __init__(self):
        self.nodes = {}                       # id -> dict(id,type,zh,sw)
        self.edges = defaultdict(list)        # id -> [(rel, neighbor, cost)]
        self.rev = defaultdict(list)          # id -> [(rel, neighbor, cost)] 反向边

    # ---------------------------------------------------------- 构建
    def add_node(self, nid, ntype, zh, sw):
        self.nodes[nid] = dict(id=nid, type=ntype, zh=zh, sw=sw)
        return nid

    def add_edge(self, src, rel, dst, cost=1.0):
        self.edges[src].append((rel, dst, cost))
        self.rev[dst].append((rel, src, cost))

    def label(self, nid, lang="zh"):
        n = self.nodes.get(nid)
        if not n:
            return ""
        return n["sw"] if lang == "sw" else n["zh"]

    def neighbors(self, nid, rels=None, backward=False):
        src = self.rev[nid] if backward else self.edges[nid]
        out = []
        for rel, nb, cost in src:
            if rels is None or rel in rels:
                out.append((rel, nb, cost))
        return out

    def stats(self):
        types = defaultdict(int)
        for n in self.nodes.values():
            types[n["type"]] += 1
        ne = sum(len(v) for v in self.edges.values())
        return dict(nodes=len(self.nodes), edges=ne, by_type=dict(types))


# ------------------------------------------------------------------ 关系代价
# 代价反映"这一步在语义上有多可信/多昂贵"，全部写死可复现；A* 会优先走便宜的边。
REL_COST = {
    "controlled_by": 1.0,
    "caused_by": 1.0,
    "belongs_to": 0.8,
    "susceptible_to": 1.0,
    "shows": 1.2,
    "confusable_with": 0.6,
}


def build_graph(kb):
    """由病害知识库自动构建双语图谱。"""
    g = KnowledgeGraph()
    for d in kb["diseases"]:
        did = d["id"]
        g.add_node("disease:" + did, "disease", d["name"], d["name_sw"])
        g.add_node("crop:" + d["crop"], "crop", d["crop"], d["crop_sw"])
        g.add_node("pathogen:" + did, "pathogen", d["pathogen"], d["pathogen_sw"])
        pt = kgdata.pathogen_type(d)
        zh, sw = kgdata.TYPE_LABELS[pt]
        g.add_node("ptype:" + pt, "ptype", zh, sw)
        kind = kgdata.SYMPTOM_KIND.get(did, "spot")
        kzh, ksw = kgdata.KIND_LABELS[kind]
        g.add_node("kind:" + kind, "kind", kzh, ksw)

        g.add_edge("crop:" + d["crop"], "susceptible_to", "disease:" + did, REL_COST["susceptible_to"])
        g.add_edge("disease:" + did, "caused_by", "pathogen:" + did, REL_COST["caused_by"])
        g.add_edge("pathogen:" + did, "belongs_to", "ptype:" + pt, REL_COST["belongs_to"])
        g.add_edge("disease:" + did, "shows", "kind:" + kind, REL_COST["shows"])
        for chem in kgdata.chemicals_of(did):
            cid, czh, csw = kgdata.CHEM_BY_ID[chem]
            g.add_node("chem:" + cid, "chem", czh, csw)
            g.add_edge("disease:" + did, "controlled_by", "chem:" + cid, REL_COST["controlled_by"])

    # 易混关系：同作物 + 同症状类别 → 互为易混（这正是"近义病害"的来源）
    by_key = defaultdict(list)
    for d in kb["diseases"]:
        by_key[(d["crop"], kgdata.SYMPTOM_KIND.get(d["id"], "spot"))].append(d["id"])
    for _k, ids in by_key.items():
        for a in ids:
            for b in ids:
                if a != b:
                    g.add_edge("disease:" + a, "confusable_with", "disease:" + b,
                               REL_COST["confusable_with"])
    return g


# ------------------------------------------------------------ 多跳问题生成
# 每类问题给出：允许走的关系、目标节点类型、目标判定规则
QUERY_SPECS = {
    "h1_drug": dict(goal_type="chem", hops=1,
                    rels={"controlled_by"}, desc="病害 → 药剂（1 跳）"),
    "h2_type": dict(goal_type="ptype", hops=2,
                    rels={"caused_by", "belongs_to"}, desc="病害 → 病原 → 类型（2 跳）"),
    "h2_peer": dict(goal_type="disease", hops=3,
                    rels={"confusable_with", "susceptible_to", "shows"}, desc="找同作物同类病害（2—3 跳）"),
    "h2_samedrug": dict(goal_type="disease", hops=2,
                        rels={"controlled_by"}, desc="病害 → 药剂 → 另一种病害（2 跳）"),
    "h3_peer_type": dict(goal_type="ptype", hops=4,
                         rels={"confusable_with", "caused_by", "belongs_to", "susceptible_to", "shows"},
                         desc="换一种同作物病害，再看它的病原类型（3—4 跳）"),
}


def _gold(kb, did, qtype):
    """每类问题的合法答案集合（可能有多个正确答案，评测时按集合判定）。"""
    facts = {d["id"]: d for d in kb["diseases"]}
    d = facts[did]
    if qtype == "h1_drug":
        return {"chem:" + c for c in kgdata.chemicals_of(did)}
    if qtype == "h2_type":
        return {"ptype:" + kgdata.pathogen_type(d)}
    if qtype == "h2_peer":
        k = kgdata.SYMPTOM_KIND.get(did, "spot")
        return {"disease:" + x["id"] for x in kb["diseases"]
                if x["id"] != did and x["crop"] == d["crop"]
                and kgdata.SYMPTOM_KIND.get(x["id"], "spot") == k}
    if qtype == "h2_samedrug":
        mine = set(kgdata.chemicals_of(did))
        if not mine:
            return set()
        return {"disease:" + x["id"] for x in kb["diseases"]
                if x["id"] != did and mine & set(kgdata.chemicals_of(x["id"]))}
    if qtype == "h3_peer_type":
        ids = {x["id"] for x in kb["diseases"] if x["id"] != did and x["crop"] == d["crop"]}
        return {"ptype:" + kgdata.pathogen_type(facts[i]) for i in ids}
    return set()


def build_multihop_questions(kb):
    """按模板生成双语多跳问题（答案集合非空的才保留）。"""
    out = []
    for qtype, spec in QUERY_SPECS.items():
        for d in kb["diseases"]:
            gold = _gold(kb, d["id"], qtype)
            if not gold:
                continue
            for li, lang in enumerate(("zh", "sw")):
                tpl = (kgdata.MH_TPL_SW if lang == "sw" else kgdata.MH_TPL_ZH)[qtype]
                text = tpl[li % len(tpl)].format(
                    name=d["name_sw"] if lang == "sw" else d["name"],
                    crop=d["crop_sw"] if lang == "sw" else d["crop"])
                out.append(dict(
                    id="{}_{}_{}".format(qtype, lang, d["id"]),
                    qtype=qtype, lang=lang, did=d["id"], text=text,
                    start="disease:" + d["id"],
                    goal_type=spec["goal_type"], hops=spec["hops"],
                    rels=sorted(spec["rels"]), gold=sorted(gold),
                    desc=spec["desc"], peer_exclude=True if qtype in ("h3_peer_type",) else False))
    return out


def mh_stats(qs):
    by = defaultdict(int)
    for q in qs:
        by[q["qtype"]] += 1
    return dict(total=len(qs), by_type=dict(by))
