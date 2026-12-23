# -*- coding: utf-8 -*-
"""把 reports/results.json 画成论文配图（纯 Pillow，无 matplotlib）。

图清单：
  fig1_architecture.png   系统总体架构（五个模块）
  fig2_crosslingual.png   双语对比编码器：跨语言检索 Recall@1
  fig3_graph_path.png     知识图谱局部子图 + 一条 A* 多跳路径
  fig4_multihop.png       多跳问答：图谱路径搜索 vs 基线
  fig5_searchers.png      三种搜索器：扩展节点数与命中率
  fig6_scaling.png        规模扩展：图规模 ↑ 时扩展节点数
  fig7_systems.png        单跳问答：五个系统端到端指标（斯瓦希里语）
  fig8_calibration.png    置信度校准：可靠性图 + 风险-覆盖率曲线
"""
import json
import math
import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(HERE, "reports")
FIGS = os.path.join(REPORTS, "figures")

FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
BG = (255, 255, 255)
INK = (15, 23, 42)
SUB = (100, 116, 139)
GRID = (226, 232, 240)
PAL = [(37, 99, 235), (220, 38, 38), (22, 163, 74), (245, 158, 11), (124, 58, 237), (8, 145, 178)]
TYPE_COLOR = {"crop": (22, 163, 74), "disease": (220, 38, 38), "pathogen": (124, 58, 237),
              "ptype": (37, 99, 235), "kind": (245, 158, 11), "chem": (8, 145, 178)}


def font(size, bold=False):
    try:
        return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)
    except Exception:
        return ImageFont.load_default()


def canvas(w, h):
    img = Image.new("RGB", (w, h), BG)
    return img, ImageDraw.Draw(img)


def text(d, xy, s, size=18, bold=False, fill=INK, anchor="la"):
    d.text(xy, s, font=font(size, bold), fill=fill, anchor=anchor)


def box(d, xy, fill, outline, r=10, width=2):
    d.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def arrow(d, p1, p2, color=SUB, width=3):
    d.line([p1, p2], fill=color, width=width)
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    L = 12
    for s in (-0.4, 0.4):
        d.line([p2, (p2[0] - L * math.cos(ang - s), p2[1] - L * math.sin(ang - s))], fill=color, width=width)


# --------------------------------------------------------------- 图 1 架构
def fig_architecture(path):
    W, H = 1700, 980
    img, d = canvas(W, H)
    text(d, (W // 2, 26), "面向低资源语言的检索增强推理系统（CRAG-LRL 2.0）总体架构", 28, True, INK, "ma")

    box(d, (50, 110, 400, 250), (239, 246, 255), PAL[0])
    text(d, (225, 132), "低资源语言问句", 21, True, PAL[0], "ma")
    text(d, (225, 172), "Dalili za ukungu wa mpunga ni zipi?", 14, False, INK, "ma")
    text(d, (225, 205), "（斯瓦希里语 / 藏语 / 维吾尔语…）", 14, False, SUB, "ma")

    box(d, (50, 290, 400, 430), (239, 246, 255), PAL[0])
    text(d, (225, 312), "双语知识库 + 知识图谱", 20, True, PAL[0], "ma")
    text(d, (225, 350), "40 条中文文档 + 8 条噪声", 14, False, SUB, "ma")
    text(d, (225, 382), "122 节点 / 221 条边的病害图谱", 14, False, SUB, "ma")

    box(d, (490, 110, 860, 300), (240, 253, 244), PAL[2])
    text(d, (675, 132), "① 双语对比语义编码器", 21, True, PAL[2], "ma")
    text(d, (675, 168), "InfoNCE 对比学习（平行句对）", 15, False, INK, "ma")
    text(d, (675, 198), "中文 / 低资源语言 → 64 维共享语义空间", 15, False, INK, "ma")
    text(d, (675, 245), "跨语言检索 Recall@1：0.8% → 75.0%", 15, True, PAL[2], "ma")

    box(d, (490, 330, 860, 520), (255, 251, 235), PAL[3])
    text(d, (675, 352), "② 对比式重排", 21, True, (180, 83, 9), "ma")
    text(d, (675, 388), "正样本：金标文档；负样本：噪声与近义病害", 15, False, INK, "ma")
    text(d, (675, 418), "6 个可解释特征 + 阈值过滤", 15, False, INK, "ma")
    text(d, (675, 465), "单跳检索 Recall@1：0.900 → 1.000", 15, True, (180, 83, 9), "ma")

    box(d, (490, 550, 860, 760), (254, 242, 242), PAL[1])
    text(d, (675, 572), "③ 事实一致性校验", 21, True, PAL[1], "ma")
    text(d, (675, 608), "引用 / 实体 / 方面 / 语义 四项核查", 15, False, INK, "ma")
    text(d, (675, 638), "支撑度不足 → 回到证据重写，无证据则拒答", 15, False, INK, "ma")
    text(d, (675, 685), "低资源幻觉率：53.3% → 0.0%", 15, True, PAL[1], "ma")

    box(d, (950, 110, 1330, 380), (245, 243, 255), PAL[4])
    text(d, (1140, 132), "④ 图谱多跳路径搜索", 21, True, PAL[4], "ma")
    text(d, (1140, 168), "A*：f = g + h，h 由编码器算语义距离", 15, False, INK, "ma")
    text(d, (1140, 198), "MCTS：UCT 选择 + 随机 rollout", 15, False, INK, "ma")
    text(d, (1140, 228), "BFS：无启发式对照", 15, False, INK, "ma")
    text(d, (1140, 275), "多跳问答命中率 100%（2—4 跳）", 15, True, PAL[4], "ma")
    text(d, (1140, 320), "平均扩展 10.8 节点 / 0.34 ms", 14, False, SUB, "ma")

    box(d, (950, 420, 1330, 700), (240, 249, 255), PAL[5])
    text(d, (1140, 442), "⑤ 置信度校准", 21, True, PAL[5], "ma")
    text(d, (1140, 478), "Platt scaling：p = σ(a·support + b)", 15, False, INK, "ma")
    text(d, (1140, 508), "在 dev 集上最小化负对数似然", 15, False, INK, "ma")
    text(d, (1140, 555), "ECE 0.273 → 0.013", 15, True, PAL[5], "ma")
    text(d, (1140, 590), "覆盖 72% 时准确率 97.7%", 14, False, INK, "ma")
    text(d, (1140, 640), "→ 让系统知道什么时候不确定", 14, True, PAL[5], "ma")

    box(d, (450, 800, 1330, 920), (248, 250, 252), SUB)
    text(d, (890, 822), "最终输出：答案 + 引用来源 + 推理路径 + 幻觉提示 + 置信度", 19, True, INK, "ma")
    text(d, (890, 862), "通过 / 修正 / 拒答 三态决策；路径可逐跳解释，便于人工复核", 15, False, SUB, "ma")

    arrow(d, (400, 180), (488, 200), PAL[0])
    arrow(d, (400, 360), (488, 420), PAL[0])
    arrow(d, (860, 205), (948, 205), PAL[2])
    arrow(d, (675, 300), (675, 328), PAL[2])
    arrow(d, (675, 520), (675, 548), PAL[3])
    arrow(d, (1140, 380), (1140, 418), PAL[4])
    arrow(d, (860, 460), (948, 300), PAL[3])
    arrow(d, (1140, 700), (1140, 798), PAL[5])
    arrow(d, (675, 760), (760, 798), PAL[1])
    img.save(path)


# ------------------------------------------------------------ 通用柱状图
def grouped_bars(path, title, groups, series, ylabel, ymax=1.0, note=None, fmt="{:.3f}"):
    W, H = 1400, 760
    img, d = canvas(W, H)
    text(d, (W // 2, 34), title, 26, True, INK, "ma")
    x0, x1, y0, y1 = 110, W - 60, 100, H - 130
    for i in range(6):
        y = y1 - (y1 - y0) * i / 5
        d.line([(x0, y), (x1, y)], fill=GRID, width=1)
        text(d, (x0 - 12, y), "{:.1f}".format(ymax * i / 5), 15, False, SUB, "rm")
    d.text((32, (y0 + y1) / 2), ylabel, font=font(16), fill=SUB, anchor="lm")
    d.line([(x0, y0), (x0, y1)], fill=SUB, width=2)
    d.line([(x0, y1), (x1, y1)], fill=SUB, width=2)
    ng, ns = len(groups), len(series)
    slot = (x1 - x0) / ng
    bw = slot * 0.74 / ns
    for gi, g in enumerate(groups):
        cx = x0 + slot * (gi + 0.5)
        for si, (sname, vals) in enumerate(series):
            v = vals[gi]
            h = (y1 - y0) * max(0.0, min(1.0, v / ymax))
            bx = cx - slot * 0.37 + bw * si
            d.rectangle([bx, y1 - h, bx + bw * 0.88, y1], fill=PAL[si % len(PAL)])
            if h > (y1 - y0) * 0.88:
                text(d, (bx + bw * 0.44, y1 - h + 6), fmt.format(v), 14, True, (255, 255, 255), "mt")
            else:
                text(d, (bx + bw * 0.44, y1 - h - 12), fmt.format(v), 14, True, PAL[si % len(PAL)], "mb")
        text(d, (cx, y1 + 14), g, 16, False, INK, "ma")
    lx = x0 + 10
    for si, (sname, _v) in enumerate(series):
        d.rectangle([lx, y1 + 54, lx + 22, y1 + 76], fill=PAL[si % len(PAL)])
        text(d, (lx + 30, y1 + 56), sname, 15, False, INK)
        lx += 44 + len(sname) * 16
    if note:
        text(d, (W // 2, H - 24), note, 15, False, SUB, "ma")
    img.save(path)


def fig_crosslingual(path, res):
    before = res["encoder"]["retrieval_unaligned"]
    after = res["encoder"]["retrieval_contrastive"]
    grouped_bars(path, "双语对比编码器：跨语言检索 Recall@1",
                 ["中文问句 → 中文文档", "斯瓦希里语问句 → 中文文档"],
                 [("通用做法（未对齐）", [before["zh"]["r1"], before["sw"]["r1"]]),
                  ("本文对比编码器", [after["zh"]["r1"], after["sw"]["r1"]])],
                 "Recall@1",
                 note="低资源语言跨语言召回：{:.1%} → {:.1%}".format(before["sw"]["r1"], after["sw"]["r1"]))


# --------------------------------------------------------- 图 3 图谱路径
def fig_graph_path(path):
    from lrrag import corpus
    from lrrag.encoder import BilingualContrastiveEncoder
    from lrrag.graph import build_graph, build_multihop_questions
    from lrrag.reasoner import GraphReasoner

    kb = corpus.build()
    g = build_graph(kb)
    enc = BilingualContrastiveEncoder.load(os.path.join(REPORTS, "encoder.json"))
    r = GraphReasoner(kb, g, enc)
    mh = build_multihop_questions(kb)
    q = next(x for x in mh if x["qtype"] == "h3_peer_type" and x["lang"] == "zh"
             and x["did"] == "rice_blast")
    res = r.solve(q, "astar")

    nodes = list(res["nodes"])
    nodes += [nb for _r, nb, _c in g.neighbors(q["start"], {"confusable_with"})]
    nodes += [nb for _r, nb, _c in g.neighbors(q["start"], {"controlled_by", "shows"})]
    nodes += [nb for _r, nb, _c in g.neighbors(q["start"], {"susceptible_to"}, backward=True)]
    nodes = list(dict.fromkeys(nodes))[:15]
    edges = []
    for a in nodes:
        for rel, b, _c in g.edges[a]:
            if b in nodes:
                edges.append((a, rel, b))
    for a in nodes:
        for rel, b, _c in g.rev[a]:
            if b in nodes:
                edges.append((b, rel, a))
    edges = list(dict.fromkeys(edges))

    W, H = 1500, 900
    img, d = canvas(W, H)
    text(d, (W // 2, 24), "知识图谱局部子图与一条 3 跳推理路径", 26, True, INK, "ma")
    text(d, (W // 2, 62), "问句：" + q["text"], 15, False, SUB, "ma")
    cx, cy, R = W // 2, H // 2 + 26, 300
    pos = {}
    for i, nid in enumerate(nodes):
        ang = -math.pi / 2 + 2 * math.pi * i / len(nodes)
        pos[nid] = (cx + R * math.cos(ang), cy + R * math.sin(ang) * 0.78)

    path_edges = list(zip(res["nodes"], res["nodes"][1:]))
    for a, rel, b in edges:
        hot = (a, b) in path_edges
        d.line([pos[a], pos[b]], fill=(220, 38, 38) if hot else (203, 213, 225),
               width=5 if hot else 2)
    for a, rel, b in edges:
        if (a, b) in path_edges:
            x1, y1 = pos[a]
            x2, y2 = pos[b]
            text(d, ((x1 + x2) / 2, (y1 + y2) / 2 - 14), rel, 12, True, (220, 38, 38), "ma")

    for nid in nodes:
        x, y = pos[nid]
        t = g.nodes[nid]["type"]
        c = TYPE_COLOR.get(t, SUB)
        hot = nid in res["nodes"]
        rr = 44 if hot else 36
        d.ellipse([x - rr, y - rr, x + rr, y + rr],
                  fill=(255, 241, 242) if hot else (248, 250, 252),
                  outline=c, width=4 if hot else 2)
        label = g.label(nid, "zh")
        if len(label) > 7:
            label = label[:6] + "…"
        text(d, (x, y - 9), t, 12, False, c, "ma")
        text(d, (x, y + rr + 8), label, 13, True if hot else False,
             (220, 38, 38) if hot else INK, "ma")

    lx, ly = 60, H - 116
    for i, (t, c) in enumerate(TYPE_COLOR.items()):
        d.ellipse([lx + i * 150, ly, lx + i * 150 + 16, ly + 16], fill=c)
        text(d, (lx + i * 150 + 24, ly + 1), t, 14, False, INK)
    text(d, (60, ly + 32), "红色 = A* 找到的推理路径；节点颜色 = 实体类型", 14, False, SUB)
    text(d, (W - 60, H - 58), "答案：" + g.label(res["answer"], "zh"), 18, True, (220, 38, 38), "ra")
    img.save(path)


# --------------------------------------------------------- 图 4 多跳对比
def fig_multihop(path, res):
    rows = res["multihop"]["rows"]
    order = ["S1 原生LLM（无检索无图）", "S2 普通单语RAG",
             "S6 本文：图谱A*路径搜索", "S7 本文：图谱MCTS路径搜索"]
    zh, sw = [], []
    for name in order:
        rz = [x for x in rows if x["system"] == name and x["lang"] == "zh"]
        rs = [x for x in rows if x["system"] == name and x["lang"] == "sw"]
        zh.append(rz[0]["acc"] if rz else 0.0)
        sw.append(rs[0]["acc"] if rs else 0.0)
    grouped_bars(path, "多跳问答（2—4 跳）回答准确率：图谱路径搜索 vs 基线",
                 ["S1 原生LLM", "S2 单语RAG", "S6 图谱A*", "S7 图谱MCTS"],
                 [("中文", zh), ("斯瓦希里语", sw)], "回答准确率", ymax=1.0,
                 note="A* 路径搜索两种语言均达 1.000；MCTS 0.795；普通单语 RAG 只有 0.654")


# --------------------------------------------------------- 图 5 搜索器
def fig_searchers(path, res):
    rows = {s["algo"]: s for s in res["multihop"]["searchers"]}
    W, H = 1500, 720
    img, d = canvas(W, H)
    text(d, (W // 2, 26), "搜索器与启发式设计的消融（多跳 test 集）", 26, True, INK, "ma")
    keys = [k for k in ("bfs", "astar_semantic", "astar", "mcts") if k in rows]
    labels = {"bfs": "BFS（无启发式）", "astar_semantic": "A*（纯语义启发式）",
              "astar": "A*（结构松弛+语义）", "mcts": "MCTS（UCT）"}
    x0, x1, y0, y1 = 120, 700, 130, 560
    text(d, ((x0 + x1) // 2, y0 - 44), "平均扩展节点数（对数轴）", 17, True, INK, "ma")
    vals = [max(1.0, rows[k]["expanded"]) for k in keys]
    vmax = max(vals) * 1.8
    for i in range(5):
        y = y1 - (y1 - y0) * i / 4
        d.line([(x0, y), (x1, y)], fill=GRID)
        text(d, (x0 - 10, y), "{:.0f}".format(10 ** (math.log10(vmax) * i / 4)), 13, False, SUB, "rm")
    for i, k in enumerate(keys):
        cx = x0 + (x1 - x0) * (i + 0.5) / len(keys)
        h = (y1 - y0) * max(0.03, math.log10(vals[i]) / math.log10(vmax))
        d.rectangle([cx - 40, y1 - h, cx + 40, y1], fill=PAL[i])
        text(d, (cx, y1 - h - 12), "{:.1f}".format(rows[k]["expanded"]), 15, True, PAL[i], "mb")
        text(d, (cx, y1 + 14), labels[k], 12, False, INK, "ma")

    x0b, x1b = 820, 1380
    text(d, ((x0b + x1b) // 2, y0 - 44), "命中金标 / 找到路径 / 平均耗时", 17, True, INK, "ma")
    for i in range(5):
        y = y1 - (y1 - y0) * i / 4
        d.line([(x0b, y), (x1b, y)], fill=GRID)
        text(d, (x0b - 10, y), "{:.1f}".format(i / 4), 13, False, SUB, "rm")
    for i, k in enumerate(keys):
        cx = x0b + (x1b - x0b) * (i + 0.5) / len(keys)
        for j, key in enumerate(("acc", "found")):
            v = rows[k][key]
            h = (y1 - y0) * v
            bx = cx - 38 + j * 40
            d.rectangle([bx, y1 - h, bx + 36, y1], fill=PAL[0] if j == 0 else PAL[2])
            text(d, (bx + 18, y1 - h - 12), "{:.2f}".format(v), 13, True,
                 PAL[0] if j == 0 else PAL[2], "mb")
        text(d, (cx, y1 + 14), labels[k], 12, False, INK, "ma")
        text(d, (cx, y1 + 40), "{:.2f} ms".format(rows[k]["ms"]), 13, True, SUB, "ma")
    d.rectangle([x0b, 618, x0b + 20, 636], fill=PAL[0])
    text(d, (x0b + 28, 618), "命中金标", 14, False, INK)
    d.rectangle([x0b + 130, 618, x0b + 150, 636], fill=PAL[2])
    text(d, (x0b + 158, 618), "找到路径", 14, False, INK)
    img.save(path)


# --------------------------------------------------------- 图 6 规模扩展
def fig_scaling(path, res):
    rows = res["multihop"]["scaling"]
    scales = []
    for r in rows:
        if r["scale"] not in scales:
            scales.append(r["scale"])
    W, H = 1400, 720
    img, d = canvas(W, H)
    text(d, (W // 2, 26), "规模扩展：图谱变大时三种搜索器的代价", 26, True, INK, "ma")
    x0, x1, y0, y1 = 140, W - 120, 120, 560
    series = {}
    for r in rows:
        series.setdefault(r["algo"], []).append(r["expanded"])
    vmax = max(max(v) for v in series.values()) * 1.15
    for i in range(5):
        y = y1 - (y1 - y0) * i / 4
        d.line([(x0, y), (x1, y)], fill=GRID)
        text(d, (x0 - 10, y), "{:.0f}".format(vmax * i / 4), 13, False, SUB, "rm")
    d.line([(x0, y0), (x0, y1)], fill=SUB, width=2)
    d.line([(x0, y1), (x1, y1)], fill=SUB, width=2)
    names = {"bfs": "BFS", "astar": "A*（语义启发式）", "mcts": "MCTS（UCT）"}
    for si, (algo, vals) in enumerate(series.items()):
        pts = []
        for i, v in enumerate(vals):
            px = x0 + (x1 - x0) * (i + 0.5) / len(vals)
            py = y1 - (y1 - y0) * v / vmax
            pts.append((px, py))
        d.line(pts, fill=PAL[si], width=3, joint="curve")
        for p, v in zip(pts, vals):
            d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=PAL[si])
            text(d, (p[0], p[1] - 16), "{:.0f}".format(v), 13, True, PAL[si], "mb")
        d.rectangle([x1 + 14, y0 + si * 30 + 6, x1 + 34, y0 + si * 30 + 20], fill=PAL[si])
        text(d, (x1 + 42, y0 + si * 30 + 2), names[algo], 14, True, PAL[si])
    for i, sc in enumerate(scales):
        px = x0 + (x1 - x0) * (i + 0.5) / len(scales)
        n = [r["disease_count"] for r in rows if r["scale"] == sc][0]
        text(d, (px, y1 + 14), sc, 15, False, INK, "ma")
        text(d, (px, y1 + 40), "病害 {} 种".format(n), 13, False, SUB, "ma")
    text(d, (W // 2, H - 36),
         "横轴：合成图谱规模（作物数 × 每作物病害数）　纵轴：平均扩展节点数", 15, False, SUB, "ma")
    img.save(path)


# --------------------------------------------------------- 图 7 单跳系统
def fig_systems(path, res):
    rows = res["rows"]
    order = ["S1 原生LLM", "S2 普通单语RAG", "S3 编码器检索(无重排)",
             "S4 本文检索(含重排)", "S5 本文完整(含校验)"]
    acc, hall, rej = [], [], []
    for name in order:
        r = [x for x in rows if x["system"] == name and x["lang"] == "sw"]
        acc.append(r[0]["acc"] if r else 0.0)
        hall.append(r[0]["hall"] if r else 0.0)
        rej.append(r[0]["rej"] if r else 0.0)
    grouped_bars(path, "单跳问答（斯瓦希里语）：五个系统的端到端指标",
                 ["回答准确率", "幻觉率", "拒答率"],
                 [("S1 原生LLM", [acc[0], hall[0], rej[0]]),
                  ("S2 单语RAG", [acc[1], hall[1], rej[1]]),
                  ("S3 仅编码器", [acc[2], hall[2], rej[2]]),
                  ("S4 +重排", [acc[3], hall[3], rej[3]]),
                  ("S5 +校验", [acc[4], hall[4], rej[4]])],
                 "比例", note="幻觉率 {:.1%} → {:.1%}；回答准确率 {:.1%} → {:.1%}".format(
                     hall[0], hall[4], acc[0], acc[4]))


# --------------------------------------------------------- 图 8 校准
def fig_calibration(path, res):
    cal = res["calibration"]
    W, H = 1500, 720
    img, d = canvas(W, H)
    text(d, (W // 2, 24), "置信度校准：可靠性图（左）与风险-覆盖率曲线（右）", 25, True, INK, "ma")

    x0, x1, y0, y1 = 110, 660, 120, 570
    text(d, ((x0 + x1) // 2, y0 - 44), "可靠性图（越贴近对角线越好）", 17, True, INK, "ma")
    for i in range(6):
        y = y1 - (y1 - y0) * i / 5
        d.line([(x0, y), (x1, y)], fill=GRID)
        text(d, (x0 - 10, y), "{:.1f}".format(i / 5), 13, False, SUB, "rm")
    d.line([(x0, y1), (x1, y1)], fill=SUB, width=2)
    d.line([(x0, y0), (x0, y1)], fill=SUB, width=2)
    d.line([(x0, y1), (x1, y0)], fill=(203, 213, 225), width=2)
    for key, col in (("reliability_before", PAL[1]), ("reliability_after", PAL[0])):
        pts = []
        for b in cal[key]:
            cx = 0.5 * (b["lo"] + b["hi"])
            pts.append((x0 + (x1 - x0) * cx, y1 - (y1 - y0) * b["acc"]))
        if len(pts) > 1:
            d.line(pts, fill=col, width=3, joint="curve")
        for p in pts:
            d.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], fill=col)
    text(d, (x0 + 10, y0 - 6), "ECE {:.3f} → {:.3f}".format(cal["ece_before"], cal["ece_after"]),
         15, True, PAL[0])
    d.rectangle([x0 + 10, y1 + 18, x0 + 30, y1 + 36], fill=PAL[1])
    text(d, (x0 + 38, y1 + 18), "校准前（support 直接当概率）", 14, False, INK)
    d.rectangle([x0 + 10, y1 + 52, x0 + 30, y1 + 70], fill=PAL[0])
    text(d, (x0 + 38, y1 + 52), "校准后（Platt scaling）", 14, False, INK)

    xb0, xb1 = 780, 1400
    text(d, ((xb0 + xb1) // 2, y0 - 44), "风险-覆盖率曲线（按置信度从高到低接受）", 17, True, INK, "ma")
    for i in range(6):
        y = y1 - (y1 - y0) * i / 5
        d.line([(xb0, y), (xb1, y)], fill=GRID)
        text(d, (xb0 - 10, y), "{:.1f}".format(i / 5), 13, False, SUB, "rm")
    d.line([(xb0, y1), (xb1, y1)], fill=SUB, width=2)
    d.line([(xb0, y0), (xb0, y1)], fill=SUB, width=2)
    for key, col in (("risk_coverage_raw", PAL[1]), ("risk_coverage_cal", PAL[0])):
        pts = []
        for cov, acc in cal[key]:
            pts.append((xb0 + (xb1 - xb0) * cov, y1 - (y1 - y0) * acc))
        d.line(pts, fill=col, width=3, joint="curve")
    text(d, (xb0 + 10, y0 - 6), "AURC {:.3f} → {:.3f}".format(cal["aurc_before"], cal["aurc_after"]),
         15, True, PAL[0])
    for i in range(6):
        px = xb0 + (xb1 - xb0) * i / 5
        text(d, (px, y1 + 10), "{:.0f}%".format(100 * i / 5), 13, False, SUB, "ma")
    text(d, ((xb0 + xb1) // 2, y1 + 38), "覆盖率（接受了多少比例的问题）", 14, False, SUB, "ma")
    text(d, (W // 2, H - 34),
         "Platt a={:.2f}, b={:.3f}；拒答阈值 {:.2f} 时覆盖 {:.0%}、准确率 {:.1%}".format(
             cal["platt"]["a"], cal["platt"]["b"], cal["threshold"]["threshold"],
             1 - cal["threshold"]["reject"], cal["threshold"]["acc"]), 15, False, SUB, "ma")
    img.save(path)


def main():
    os.makedirs(FIGS, exist_ok=True)
    with open(os.path.join(REPORTS, "results.json"), encoding="utf-8") as f:
        res = json.load(f)
    fig_architecture(os.path.join(FIGS, "fig1_architecture.png"))
    fig_crosslingual(os.path.join(FIGS, "fig2_crosslingual.png"), res)
    fig_graph_path(os.path.join(FIGS, "fig3_graph_path.png"))
    fig_multihop(os.path.join(FIGS, "fig4_multihop.png"), res)
    fig_searchers(os.path.join(FIGS, "fig5_searchers.png"), res)
    fig_scaling(os.path.join(FIGS, "fig6_scaling.png"), res)
    fig_systems(os.path.join(FIGS, "fig7_systems.png"), res)
    fig_calibration(os.path.join(FIGS, "fig8_calibration.png"), res)
    print("    已生成 8 张图：fig1_architecture / fig2_crosslingual / fig3_graph_path / "
          "fig4_multihop / fig5_searchers / fig6_scaling / fig7_systems / fig8_calibration")


if __name__ == "__main__":
    main()
