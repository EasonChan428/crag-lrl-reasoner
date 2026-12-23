# -*- coding: utf-8 -*-
"""模块④ 的推理内核：图谱多跳路径搜索（A* / MCTS / BFS）。

三种搜索器跑的是同一个状态空间、同一套目标判定、同一份边代价，只换"怎么挑下一个节点"：
  · BFS   ：不看任何语义信息，逐层穷举 → 对照基线（等价于"只知道拓扑"）
  · A*    ：f = g + h，g 是边的语义代价，h 用双语对比编码器算"节点标签与问句的语义距离"
            → 老师建议里的"经典启发式搜索"
  · MCTS  ：UCT 选择 + 随机 rollout，不需要可采纳的启发式，适合边代价不准的场景
            → 用访问次数选出的最佳路径

目标判定（goal_test）只用**结构化约束**，绝不看答案集合（否则就是抄答案）：
  例如"与 X 同作物、症状同类的另一种病害"= 目标节点类型是病害、≠ 起点、
  与起点同作物、与起点同症状类别 —— 这些约束都可以在图上验证。
"""
import heapq
import math
import random
import time

from .util import cosine

# 允许的关系与代价从 graph.py 传入（避免循环 import）
class Query:
    """一次查询的形式化描述。"""

    def __init__(self, text, lang, start, goal_type, rels, goal_test, max_hops, qtype=""):
        self.text = text
        self.lang = lang
        self.start = start
        self.goal_type = goal_type
        self.rels = set(rels)
        self.goal_test = goal_test
        self.max_hops = max_hops
        self.qtype = qtype


def make_heuristic(g, enc, query_text, lang, cache=None, node_text=None, relaxed=None):
    """启发式 h(n)：估计"离目标还有多远"。

    两种设计的消融（论文 4.4 节）：
      · 纯语义版（relaxed=None）：h = 1 − cos(编码器(节点文本), 编码器(问句))
        在图谱上并不好用——同作物病害的标签几乎一样，余弦分不开，A* 退化成 BFS。
      · 结构松弛 + 语义微调（本文采用）：先用**只看节点自身**的松弛约束判断
        "这个节点是否已经满足目标要求"，再加一点语义距离做平局裁决：
            h = 2.0·[不满足松弛约束] + 0.35·(1 − cos)
        这和无信息搜索里"用目标坐标算欧氏距离"是同一件事：只是估计，不是答案本身。
    """
    cache = cache if cache is not None else {}
    qv = enc.encode(query_text, lang)
    def h(nid):
        v = cache.get(nid)
        if v is None:
            txt = node_text(nid) if node_text else g.label(nid, lang)
            v = enc.encode(txt, lang)
            cache[nid] = v
        sem = 1.0 - cosine(qv, v)
        if relaxed is None:
            return sem
        return (0.0 if relaxed(nid) else 2.0) + 0.35 * sem
    return h


def _expand(g, node, rels):
    out = []
    for rel, nb, cost in g.neighbors(node, rels):
        out.append((rel, nb, cost))
    for rel, nb, cost in g.neighbors(node, rels, backward=True):
        out.append(("^" + rel, nb, cost))
    return out


# ------------------------------------------------------------------ A*
def astar(g, q, h, max_expand=400):
    t0 = time.perf_counter()
    start = q.start
    frontier = [(h(start), 0.0, (start,), ())]
    best = {start: 0.0}
    expanded = 0
    while frontier:
        f, gc, nodes, rels = heapq.heappop(frontier)
        node = nodes[-1]
        expanded += 1
        if q.goal_test(nodes, node):
            return dict(found=True, nodes=list(nodes), rels=list(rels), cost=gc,
                        expanded=expanded, ms=(time.perf_counter() - t0) * 1000, algo="A*")
        if len(rels) >= q.max_hops or expanded > max_expand:
            continue
        for rel, nb, cost in _expand(g, node, q.rels):
            if nb in nodes:                      # 不重复访问同一节点
                continue
            ng = gc + cost
            key = (nb, len(rels) + 1)
            if key in best and best[key] <= ng + 1e-9:
                continue
            best[key] = ng
            heapq.heappush(frontier, (ng + h(nb), ng, nodes + (nb,), rels + (rel,)))
    return dict(found=False, nodes=[start], rels=[], cost=float("inf"),
                expanded=expanded, ms=(time.perf_counter() - t0) * 1000, algo="A*")


# ------------------------------------------------------------------ BFS
def bfs(g, q, max_expand=400):
    """不启发式的对照：按跳数逐层展开（f = g，只用边代价排序）。"""
    t0 = time.perf_counter()
    start = q.start
    frontier = [(0.0, (start,), ())]
    expanded = 0
    seen = {(start, 0)}
    while frontier:
        gc, nodes, rels = heapq.heappop(frontier)
        node = nodes[-1]
        expanded += 1
        if q.goal_test(nodes, node):
            return dict(found=True, nodes=list(nodes), rels=list(rels), cost=gc,
                        expanded=expanded, ms=(time.perf_counter() - t0) * 1000, algo="BFS")
        if len(rels) >= q.max_hops or expanded > max_expand:
            continue
        for rel, nb, cost in _expand(g, node, q.rels):
            if nb in nodes:
                continue
            key = (nb, len(rels) + 1)
            if key in seen:
                continue
            seen.add(key)
            heapq.heappush(frontier, (gc + cost, nodes + (nb,), rels + (rel,)))
    return dict(found=False, nodes=[start], rels=[], cost=float("inf"),
                expanded=expanded, ms=(time.perf_counter() - t0) * 1000, algo="BFS")


# ------------------------------------------------------------------ MCTS
class _MN:
    __slots__ = ("nodes", "rels", "parent", "children", "untried", "visits", "value")

    def __init__(self, nodes, rels, parent=None, untried=None):
        self.nodes = nodes
        self.rels = rels
        self.parent = parent
        self.children = []
        self.untried = untried or []
        self.visits = 0
        self.value = 0.0


def mcts(g, q, h, iters=140, c=1.4, seed=7):
    """轻量 UCT 蒙特卡洛树搜索（不需要可采纳启发式）。"""
    t0 = time.perf_counter()
    rng = random.Random(seed)
    root = _MN((q.start,), (), None, _expand(g, q.start, q.rels))
    expanded = 0
    for _ in range(iters):
        node = root
        # 1) 选择
        while not node.untried and node.children:
            best, best_score = None, -1e9
            for ch in node.children:
                if ch.visits == 0:
                    score = 1e9
                else:
                    score = ch.value / ch.visits + c * math.sqrt(math.log(node.visits + 1) / ch.visits)
                if score > best_score:
                    best, best_score = ch, score
            node = best
        # 2) 扩展一步
        if node.untried and len(node.rels) < q.max_hops:
            rel, nb, cost = node.untried.pop(rng.randrange(len(node.untried)))
            child = _MN(node.nodes + (nb,), node.rels + (rel,), node, _expand(g, nb, q.rels))
            node.children.append(child)
            node = child
            expanded += 1
        # 3) 模拟（随机走到底，看能不能碰到目标）
        cur_nodes, cur_rels = node.nodes, node.rels
        reward = 1.0 if q.goal_test(cur_nodes, cur_nodes[-1]) else 0.0
        best_h = h(cur_nodes[-1])
        while reward == 0.0 and len(cur_rels) < q.max_hops:
            moves = [m for m in _expand(g, cur_nodes[-1], q.rels) if m[1] not in cur_nodes]
            if not moves:
                break
            rel, nb, cost = moves[rng.randrange(len(moves))]
            cur_nodes = cur_nodes + (nb,)
            cur_rels = cur_rels + (rel,)
            expanded += 1
            best_h = min(best_h, h(nb))
            if q.goal_test(cur_nodes, nb):
                reward = 1.0
        if reward == 0.0:
            reward = 0.15 * (1.0 - best_h)      # 没找到目标也给一点启发式回报
        # 4) 回传
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent

    # 找出访问次数最多的子树里的最佳路径
    node = root
    while node.children:
        node = max(node.children, key=lambda ch: (ch.visits, ch.value / max(1, ch.visits)))
    found = q.goal_test(node.nodes, node.nodes[-1])
    return dict(found=found, nodes=list(node.nodes), rels=list(node.rels),
                cost=sum(1.0 for _ in node.rels), expanded=expanded,
                ms=(time.perf_counter() - t0) * 1000, algo="MCTS")
