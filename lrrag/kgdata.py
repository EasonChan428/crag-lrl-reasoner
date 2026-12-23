# -*- coding: utf-8 -*-
"""图谱侧的知识补充：病原类型、症状类别、防治药剂（双语）。

这三个字段是"多跳推理"的支点：
  病害 —病原→ 病原体 —类型→ {真菌/卵菌/细菌/病毒}
  病害 —症状→ 症状类别
  病害 —防治→ 药剂
有了它们，就可以构造"A 的同作物同类病害""与 A 用同一种药的另一种病害"
这类**必须走 2—3 跳才能回答**的问题。
"""

# --------------------------------------------------- 症状类别（5 类，双语）
KIND_LABELS = {
    "spot": ("叶斑/病斑类", "madoa ya majani"),
    "wilt": ("萎蔫类", "kunyauka"),
    "mold": ("霉层/粉状类", "ukungu"),
    "mosaic": ("花叶/病毒类", "batobato"),
    "smut": ("畸变/黑穗类", "uvimbe"),
}

SYMPTOM_KIND = {
    "rice_blast": "spot",
    "rice_sheath_blight": "mold",
    "rice_bacterial_blight": "spot",
    "maize_leaf_blight": "spot",
    "maize_rust": "spot",
    "tomato_late_blight": "mold",
    "tomato_early_blight": "spot",
    "potato_late_blight": "mold",
    "banana_wilt": "wilt",
    "banana_sigatoka": "spot",
    "coffee_rust": "spot",
    "cotton_wilt": "wilt",
    "cassava_mosaic": "mosaic",
    "groundnut_leaf_spot": "spot",
    "sorghum_anthracnose": "spot",
    "wheat_powdery_mildew": "mold",
    "wheat_stripe_rust": "spot",
    "soybean_mosaic": "mosaic",
    "citrus_canker": "spot",
    "tea_blister_blight": "smut",
    "sugarcane_smut": "smut",
    "grape_downy_mildew": "mold",
    "pepper_bacterial_wilt": "wilt",
    "onion_purple_blotch": "spot",
    "rice_false_smut": "smut",
    "rice_brown_spot": "spot",
    "rice_bacterial_streak": "spot",
    "maize_southern_blight": "spot",
    "maize_stalk_rot": "wilt",
    "tomato_gray_mold": "mold",
    "tomato_leaf_mold": "mold",
    "potato_early_blight": "spot",
    "potato_ring_rot": "wilt",
    "banana_yellow_sigatoka": "spot",
    "banana_bunchy_top": "mosaic",
    "wheat_fusarium_head_blight": "mold",
    "wheat_septoria": "spot",
    "citrus_greening": "wilt",
    "citrus_scab": "spot",
    "cotton_verticillium_wilt": "wilt",
}

# ------------------------------------------------------- 病原类型（4 类，双语）
TYPE_LABELS = {
    "fungus": ("真菌", "kuvu"),
    "oomycete": ("卵菌", "oomycete"),
    "bacterium": ("细菌", "bakteria"),
    "virus": ("病毒", "virusi"),
}


def pathogen_type(d):
    """按病原字符串判定类别（规则来自农学常识，可人工覆盖）。"""
    p = d["pathogen"]
    if "病毒" in p:
        return "virus"
    if "单胞菌" in p or "雷尔氏菌" in p:
        return "bacterium"
    if "疫霉" in p or "单轴霉" in p:
        return "oomycete"
    return "fungus"


# ----------------------------------------------------- 药剂表（id, 中文, 斯语）
CHEMICALS = [
    ("tricyclazole", "三环唑", "tricyclazole"),
    ("isoprothiolane", "稻瘟灵", "isoprothiolane"),
    ("validamycin", "井冈霉素", "validamycin"),
    ("tebuconazole", "戊唑醇", "tebuconazole"),
    ("triadimefon", "三唑酮", "triadimefon"),
    ("dimethomorph", "烯酰吗啉", "dimethomorph"),
    ("difenoconazole", "苯醚甲环唑", "difenoconazole"),
    ("fluazinam", "氟啶胺", "fluazinam"),
    ("propiconazole", "丙环唑", "propiconazole"),
    ("mancozeb", "代森锰锌", "mancozeb"),
    ("carbendazim", "多菌灵", "carbendazim"),
    ("chlorothalonil", "百菌清", "chlorothalonil"),
    ("bordeaux", "波尔多液", "Bordeaux"),
    ("copper", "铜制剂", "dawa ya shaba"),
    ("procymidone", "腐霉利", "procymidone"),
]

# 每种病害防治措施里用到的药剂（对照 control / control_sw 文本整理）
DISEASE_CHEMICALS = {
    "rice_blast": ["tricyclazole", "isoprothiolane"],
    "rice_sheath_blight": ["validamycin"],
    "rice_bacterial_blight": [],
    "maize_leaf_blight": ["tebuconazole"],
    "maize_rust": ["triadimefon"],
    "tomato_late_blight": ["dimethomorph"],
    "tomato_early_blight": ["difenoconazole"],
    "potato_late_blight": ["fluazinam"],
    "banana_wilt": [],
    "banana_sigatoka": ["propiconazole"],
    "coffee_rust": ["tebuconazole"],
    "cotton_wilt": [],
    "cassava_mosaic": [],
    "groundnut_leaf_spot": ["mancozeb"],
    "sorghum_anthracnose": [],
    "wheat_powdery_mildew": ["tebuconazole"],
    "wheat_stripe_rust": ["triadimefon"],
    "soybean_mosaic": [],
    "citrus_canker": ["copper"],
    "tea_blister_blight": ["carbendazim"],
    "sugarcane_smut": [],
    "grape_downy_mildew": ["bordeaux"],
    "pepper_bacterial_wilt": [],
    "onion_purple_blotch": ["chlorothalonil"],
    "rice_false_smut": ["tebuconazole"],
    "rice_brown_spot": ["carbendazim"],
    "rice_bacterial_streak": [],
    "maize_southern_blight": ["mancozeb"],
    "maize_stalk_rot": [],
    "tomato_gray_mold": ["procymidone"],
    "tomato_leaf_mold": ["chlorothalonil"],
    "potato_early_blight": ["mancozeb"],
    "potato_ring_rot": [],
    "banana_yellow_sigatoka": ["propiconazole"],
    "banana_bunchy_top": [],
    "wheat_fusarium_head_blight": ["carbendazim"],
    "wheat_septoria": ["tebuconazole"],
    "citrus_greening": [],
    "citrus_scab": ["copper"],
    "cotton_verticillium_wilt": [],
}


def chemicals_of(did):
    return list(DISEASE_CHEMICALS.get(did, []))


CHEM_BY_ID = {c[0]: c for c in CHEMICALS}

# ------------------------------------------------------ 多跳问题模板（双语）
MH_TPL_ZH = {
    "h1_drug": ["{name}防治时用什么药剂？", "防治{name}要用哪些药？"],
    "h2_type": ["{name}的病原属于哪一类？", "{name}是由真菌、细菌还是病毒引起的？"],
    "h2_peer": ["与{name}同作物、症状同类的另一种病害是什么？",
                "和{name}一样出现在{crop}上、症状类别相同的病害还有哪种？"],
    "h2_samedrug": ["与{name}使用同一种防治药剂的另一种病害是什么？",
                    "哪种病害和{name}用同一种药防治？"],
    "h3_peer_type": ["与{name}同作物的另一种病害，其病原属于哪一类？",
                     "同作物病害（不是{name}）的病原类型是什么？"],
}

MH_TPL_SW = {
    "h1_drug": ["Dawa gani hutumika kudhibiti {name}?", "Ni dawa zipi za kudhibiti {name}?"],
    "h2_type": ["Chanzo cha {name} ni kuvu, bakteria au virusi?",
                "{name} huletwa na kundi gani la vimelea?"],
    "h2_peer": ["Ni ugonjwa gani mwingine wa {crop} wenye dalili za aina moja na {name}?",
                "Kando na {name}, ugonjwa gani wa {crop} una dalili zinazofanana?"],
    "h2_samedrug": ["Ni ugonjwa gani mwingine unaotibiwa kwa dawa ile ile ya {name}?",
                    "Ugonjwa gani mwingine hutumia dawa sawa na {name}?"],
    "h3_peer_type": ["Ugonjwa mwingine wa {crop} (si {name}) huletwa na kundi gani la vimelea?",
                     "Vimelea vya ugonjwa mwingine wa {crop} ni vya kundi gani?"],
}
