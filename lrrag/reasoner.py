# -*- coding: utf-8 -*-
"""把图谱 + 搜索器 + 校验串成一个可评测的"多跳推理器"。

对外只暴露两个方法：
  make_query(mhq)      把一条多跳问题变成形式化 Query（目标判定只用结构化约束）
  solve(mhq, algo)     跑 A* / MCTS / BFS，返回答案节点、路径、扩展节点数、耗时
另外提供 answer_text() 生成用户可读答案（含路径解释），以及 verify() 做结构化自校验。
"""
from .graph import REL_COST
from .pathsearch import Query, astar, bfs, make_heuristic, mcts

ALGOS = {"astar": astar, "mcts": mcts, "bfs": bfs}


class GraphReasoner:
    def __init__(self, kb, g, enc):
        self.kb = kb
        self.g = g
        self.enc = enc
        self._hcache = {}
        self.facts = {d["id"]: d for d in kb["diseases"]}

    # ---------------------------------------------------------- 图上的小工具
    def _out(self, node, rel):
        return [nb for r, nb, _c in self.g.neighbors(node, {rel})]

    def crop_of(self, disease_node):
        out = self._out(disease_node, "susceptible_to")
        return out[0] if out else None

    def kind_of(self, disease_node):
        out = self._out(disease_node, "shows")
        return out[0] if out else None

    def chems_of(self, disease_node):
        return set(self._out(disease_node, "controlled_by"))

    # ---------------------------------------------------------- 目标判定
    def make_query(self, mhq):
        start = mhq["start"]
        qt = mhq["qtype"]
        g = self.g

        if qt == "h1_drug":
            test = lambda nodes, node: node.startswith("chem:")
            relaxed = lambda node: node.startswith("chem:")
        elif qt == "h2_type":
            test = lambda nodes, node: node.startswith("ptype:")
            relaxed = lambda node: node.startswith("ptype:")
        elif qt == "h2_peer":
            c0, k0 = self.crop_of(start), self.kind_of(start)
            def test(nodes, node, c0=c0, k0=k0):
                return (node.startswith("disease:") and node != start
                        and self.crop_of(node) == c0 and self.kind_of(node) == k0)
            relaxed = lambda node, t=test: t((start,), node)
        elif qt == "h2_samedrug":
            mine = self.chems_of(start)
            def test(nodes, node, mine=mine):
                return (node.startswith("disease:") and node != start
                        and bool(self.chems_of(node) & mine))
            relaxed = lambda node, t=test: t((start,), node)
        elif qt == "h3_peer_type":
            c0 = self.crop_of(start)
            # 松弛版：只看节点自身——"这个病原类型是否属于某个同作物的其它病害"
            peer_types = set()
            for _r, dnode, _c in g.neighbors("crop:" + self.facts[mhq["did"]]["crop"],
                                             {"susceptible_to"}):
                if dnode == start:
                    continue
                for _r2, pnode, _c2 in g.neighbors(dnode, {"caused_by"}):
                    peer_types.update(self._out(pnode, "belongs_to"))
            def test(nodes, node, c0=c0):
                if not node.startswith("ptype:"):
                    return False
                for d in nodes[:-1]:
                    if d.startswith("disease:") and d != start and self.crop_of(d) == c0:
                        for _r, pnode, _c in g.neighbors(d, {"caused_by"}):
                            if node in self._out(pnode, "belongs_to"):
                                return True
                return False
            relaxed = lambda node, pt=peer_types: node in pt
        else:
            raise ValueError("unknown qtype " + qt)

        q = Query(text=mhq["text"], lang=mhq["lang"], start=start,
                  goal_type=mhq["goal_type"], rels=mhq["rels"],
                  goal_test=test, max_hops=mhq["hops"], qtype=qt)
        q.relaxed = relaxed
        return q

    # ---------------------------------------------------------- 属性增强的启发式
    def node_text(self, nid, lang):
        """节点文本 = 节点标签 + 一跳属性（作物 / 症状类别），给启发式提供区分度。"""
        n = self.g.nodes.get(nid)
        parts = [self.g.label(nid, lang)]
        if n and n["type"] == "disease":
            parts += [self.g.label(nb, lang) for _r, nb, _c in self.g.neighbors(nid, {"shows"})]
            parts += [self.g.label(nb, lang)
                      for _r, nb, _c in self.g.neighbors(nid, {"susceptible_to"}, backward=True)]
        return " ".join(p for p in parts if p)

    def query_text(self, mhq):
        """问句文本也补上起点属性，这样"同作物同类"才有语义可比性。"""
        return mhq["text"] + " " + self.node_text(mhq["start"], mhq["lang"])

    # ---------------------------------------------------------- 求解
    def solve(self, mhq, algo="astar", heuristic="structural"):
        """algo: astar / mcts / bfs；heuristic: structural（本文）/ semantic（消融用）。"""
        q = self.make_query(mhq)
        algo = "astar" if algo == "a*" else algo
        if algo in ("astar", "mcts"):
            lang = mhq["lang"]
            h = make_heuristic(self.g, self.enc, self.query_text(mhq), lang, self._hcache,
                               node_text=lambda n: self.node_text(n, lang),
                               relaxed=(q.relaxed if heuristic == "structural" else None))
            res = astar(self.g, q, h) if algo == "astar" else mcts(self.g, q, h)
        else:
            res = bfs(self.g, q)
        res["answer"] = res["nodes"][-1] if res["nodes"] else None
        res["gold_hit"] = bool(res["found"] and res["answer"] in set(mhq["gold"]))
        res["qtype"] = mhq["qtype"]
        return res

    # ---------------------------------------------------------- 组织输出
    def path_text(self, res, lang="sw"):
        if not res.get("rels"):
            return ""
        parts = [self.g.label(res["nodes"][0], lang)]
        for rel, nb in zip(res["rels"], res["nodes"][1:]):
            parts.append("--{}--> {}".format(rel.lstrip("^"), self.g.label(nb, lang)))
        return " ".join(parts)

    def answer_text(self, mhq, res):
        if not res.get("found"):
            return None
        lang = mhq["lang"]
        node = res["answer"]
        label = self.g.label(node, lang)
        path = self.path_text(res, lang)
        zh = (lang == "zh")
        head = "答案：" if zh else "Jibu: "
        why = "推理路径：" if zh else "Njia ya hitimisho: "
        return head + label + "\n" + why + path

    # ---------------------------------------------------------- 结构化自校验
    def verify(self, mhq, res):
        """校验"答案是否被图谱证据支撑"：路径每条边都要真实存在，且目标类型正确。"""
        if not res.get("found"):
            return dict(ok=False, support=0.0, issue="未找到满足约束的路径")
        nodes, rels = res["nodes"], res["rels"]
        ok_edges = 0
        for i, rel in enumerate(rels):
            src, dst = nodes[i], nodes[i + 1]
            real = rel.lstrip("^")
            if rel.startswith("^"):
                # 反向走过的一步：图上真实存在的方向是 dst --real--> src
                found = any(r == real and nb == src for r, nb, _c in self.g.edges[dst])
            else:
                found = any(r == real and nb == dst for r, nb, _c in self.g.edges[src])
            if found:
                ok_edges += 1
        ratio = ok_edges / max(1, len(rels))
        type_ok = nodes[-1].split(":")[0] == mhq["goal_type"]
        support = 0.7 * ratio + 0.3 * (1.0 if type_ok else 0.0)
        return dict(ok=support >= 0.99, support=support,
                    issue="" if support >= 0.99 else "路径边或目标类型与图谱不符")

    # ---------------------------------------------------------- 路由
    @staticmethod
    def is_multihop(text, lang):
        """极简规则路由：出现"另一种/还有/同作物/同一种药/哪一类"等多跳线索词就走图谱。"""
        t = text.lower()
        if lang == "zh":
            keys = ("另一种", "还有哪", "同作物", "同一种", "哪一类", "不属于")
        else:
            keys = ("mwingine", "kando na", "ile ile", "kundi gani", "sawa na")
        return any(k in t for k in keys)
