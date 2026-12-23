# -*- coding: utf-8 -*-
"""lrrag：面向低资源语言幻觉抑制的对比式检索增强生成（CRAG-LRL）。

包结构：
    util.py       文本归一化、稀疏/稠密特征、BM25、指标
    corpus.py     双语小知识库 + 平行句对 + 问题集
    encoder.py    模块① 双语对比语义编码器（InfoNCE）
    reranker.py   模块② 对比式重排（pairwise margin）
    generator.py  生成端（受控仿真的低资源 LLM）
    checker.py    模块③ 事实一致性校验分支（含修正/拒答）
    evaluate.py   四系统端到端评测 + 校验器检测能力分析
"""

__version__ = "1.0.0"
__all__ = ["util", "corpus", "encoder", "reranker", "generator", "checker", "evaluate"]
