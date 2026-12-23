# -*- coding: utf-8 -*-
"""把知识库从 24 条病害扩充到 40 条（重点补齐"同作物多病害"，让多跳问题有题可出）。

运行：python _extend_kb.py
作用：把 EXTRA 里的 16 条病害追加写入 lrrag/corpus.py，并补齐 lrrag/kgdata.py 的
      SYMPTOM_KIND / DISEASE_CHEMICALS / CHEMICALS。脚本本身可重复运行（会先检查是否已追加）。
"""
import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, "lrrag", "corpus.py")
KGDATA = os.path.join(HERE, "lrrag", "kgdata.py")

# 追加的 16 条病害（字段与 corpus.DISEASES 完全一致）
EXTRA = [
    dict(id="rice_false_smut", crop="水稻", crop_sw="mpunga", name="稻曲病", name_sw="uvimbe wa punje za mpunga",
         pathogen="稻绿核菌 Ustilaginoidea virens", pathogen_sw="kuvu Ustilaginoidea virens",
         symptom="部分谷粒膨大成墨绿色孢子球，穗部被菌丝缠结",
         symptom_sw="punje chache zinavimba na kuwa mipira ya kijani iliyokolea, suke linafungwa na ukungu",
         control="选用抗病品种、合理施肥避免偏施氮肥，发病初期喷施戊唑醇",
         control_sw="tumia mbegu sugu, tumia mbolea kwa kiasi usizidishe nitrojeni, nyunyiza tebuconazole mwanzoni"),
    dict(id="rice_brown_spot", crop="水稻", crop_sw="mpunga", name="胡麻斑病", name_sw="madoa ya kahawia ya mpunga",
         pathogen="稻平脐蠕孢 Bipolaris oryzae", pathogen_sw="kuvu Bipolaris oryzae",
         symptom="叶片出现椭圆形褐色小斑，外围有明显黄晕",
         symptom_sw="majani yana madoa madogo ya kahawia yenye umbo la mviringo, pembezoni kuna mzunguko wa njano",
         control="增施钾肥、播前种子消毒，发病期喷施多菌灵",
         control_sw="ongeza mbolea ya potasiamu, safisha mbegu kabla ya kupanda, nyunyiza carbendazim"),
    dict(id="rice_bacterial_streak", crop="水稻", crop_sw="mpunga", name="细菌性条斑病", name_sw="mistari ya bakteria ya mpunga",
         pathogen="稻黄单胞菌条斑致病变种 Xanthomonas oryzae pv. oryzicola", pathogen_sw="bakteria Xanthomonas oryzae pv. oryzicola",
         symptom="叶脉间出现水浸状狭条斑，湿度大时渗出蜜黄色菌脓",
         symptom_sw="kati ya mishipa ya jani kuna mistari nyembamba yenye maji, unyevu ukiwa mwingi unatoa ute wa njano",
         control="清除病残体、避免串灌漫灌、选用抗病品种",
         control_sw="ondoa mabaki ya ugonjwa, epuka kumwagilia kwa mafuriko, tumia mbegu sugu"),
    dict(id="maize_southern_blight", crop="玉米", crop_sw="mahindi", name="小斑病", name_sw="madoa madogo ya majani ya mahindi",
         pathogen="玉蜀黍平脐蠕孢 Bipolaris maydis", pathogen_sw="kuvu Bipolaris maydis",
         symptom="叶片出现椭圆形黄褐色小斑，边缘呈紫褐色",
         symptom_sw="majani yana madoa madogo ya njano-kahawia, ukingo wake ni wa zambarau",
         control="轮作换茬、清除病残体，发病初期喷施代森锰锌",
         control_sw="badilisha zao, ondoa mabaki ya ugonjwa, nyunyiza mancozeb mwanzoni"),
    dict(id="maize_stalk_rot", crop="玉米", crop_sw="mahindi", name="茎腐病", name_sw="kuoza kwa shina la mahindi",
         pathogen="禾谷镰刀菌 Fusarium graminearum", pathogen_sw="kuvu Fusarium graminearum",
         symptom="茎基部变褐软腐，植株提早枯死易倒伏",
         symptom_sw="msingi wa shina unakuwa kahawia na kuoza, mmea unakauka mapema na huanguka",
         control="合理密植、增施钾肥、清除病残体",
         control_sw="panda kwa nafasi sahihi, ongeza mbolea ya potasiamu, ondoa mabaki ya ugonjwa"),
    dict(id="tomato_gray_mold", crop="番茄", crop_sw="nyanya", name="灰霉病", name_sw="ukungu wa kijivu wa nyanya",
         pathogen="灰葡萄孢 Botrytis cinerea", pathogen_sw="kuvu Botrytis cinerea",
         symptom="果实与叶片出现水浸状软腐，表面生厚层灰色霉",
         symptom_sw="matunda na majani yana madoa yenye maji na kuoza, juu yake kuna ukungu mnene wa kijivu",
         control="降低棚内湿度、及时摘除病叶病果，喷施腐霉利",
         control_sw="punguza unyevu chini ya kitalu, ondoa majani na matunda ya ugonjwa, nyunyiza procymidone"),
    dict(id="tomato_leaf_mold", crop="番茄", crop_sw="nyanya", name="叶霉病", name_sw="ukungu wa majani ya nyanya",
         pathogen="黄褐孢霉 Passalora fulva", pathogen_sw="kuvu Passalora fulva",
         symptom="叶背生灰紫色绒状霉层，叶正面出现边界不清的黄斑",
         symptom_sw="nyuma ya jani kuna ukungu wa kijivu-zambarau, uso wa jani una madoa ya njano yasiyo na ukingo wazi",
         control="加强通风降湿、清除病叶，发病期喷施百菌清",
         control_sw="ongeza upepo na punguza unyevu, ondoa majani ya ugonjwa, nyunyiza chlorothalonil"),
    dict(id="potato_early_blight", crop="马铃薯", crop_sw="viazi", name="早疫病", name_sw="madoa ya mapema ya viazi",
         pathogen="茄链格孢 Alternaria solani", pathogen_sw="kuvu Alternaria solani",
         symptom="下部叶片出现同心轮纹褐色斑，逐渐向上蔓延",
         symptom_sw="majani ya chini yana madoa ya kahawia yenye mistari ya mviringo, yanaenea juu",
         control="轮作换茬、清除病残体，发病初期喷施代森锰锌",
         control_sw="badilisha zao, ondoa mabaki ya ugonjwa, nyunyiza mancozeb mwanzoni"),
    dict(id="potato_ring_rot", crop="马铃薯", crop_sw="viazi", name="环腐病", name_sw="kuoza kwa mzunguko wa viazi",
         pathogen="密执安棒杆菌 Clavibacter michiganensis", pathogen_sw="bakteria Clavibacter michiganensis",
         symptom="块茎维管束呈环状腐烂，挤压可从脐部溢出乳白色菌脓",
         symptom_sw="mishipa ya viazi inaharibika kwa mzunguko, ukikamua unatoka ute mweupe",
         control="使用无病种薯、切刀消毒、轮作",
         control_sw="tumia viazi safi vya kupanda, safisha kisu cha kukata, badilisha zao"),
    dict(id="banana_yellow_sigatoka", crop="香蕉", crop_sw="ndizi", name="黄叶斑病", name_sw="madoa ya njano ya ndizi",
         pathogen="香蕉尾孢 Pseudocercospora musae", pathogen_sw="kuvu Pseudocercospora musae",
         symptom="叶片出现黄色细条斑，后期变褐连片",
         symptom_sw="majani yana mistari nyembamba ya njano, baadaye inakuwa kahawia na kuungana",
         control="清除病叶、加强通风，发病期喷施丙环唑",
         control_sw="ondoa majani ya ugonjwa, ongeza upepo, nyunyiza propiconazole"),
    dict(id="banana_bunchy_top", crop="香蕉", crop_sw="ndizi", name="束顶病", name_sw="ugonjwa wa kilele kifupi cha ndizi",
         pathogen="香蕉束顶病毒 BBTV", pathogen_sw="virusi BBTV",
         symptom="新叶变短变窄并直立成束，叶脉出现深绿色条纹",
         symptom_sw="majani mapya yanakuwa mafupi na membamba yakisimama kama kifungu, mishipa ina mistari ya kijani iliyokolea",
         control="使用无毒组培苗、防治蚜虫、拔除病株",
         control_sw="tumia miche safi ya maabara, dhibiti vidukari, ng'oa mimea migonjwa"),
    dict(id="wheat_fusarium_head_blight", crop="小麦", crop_sw="ngano", name="赤霉病", name_sw="ukungu wa suke la ngano",
         pathogen="禾谷镰刀菌 Fusarium graminearum", pathogen_sw="kuvu Fusarium graminearum",
         symptom="小穗枯白，潮湿时基部生粉红色霉层，籽粒皱缩",
         symptom_sw="masuke madogo yanakauka na kuwa meupe, unyevu ukiwepo kuna ukungu wa rangi ya pinki, punje zinakunywa",
         control="轮作、适期播种，扬花期喷施多菌灵",
         control_sw="badilisha zao, panda kwa wakati, nyunyiza carbendazim wakati wa kutoa maua"),
    dict(id="wheat_septoria", crop="小麦", crop_sw="ngano", name="叶枯病", name_sw="madoa ya majani ya ngano",
         pathogen="小麦叶枯病菌 Zymoseptoria tritici", pathogen_sw="kuvu Zymoseptoria tritici",
         symptom="叶片出现不规则褐色斑，斑内散生黑色小粒点",
         symptom_sw="majani yana madoa ya kahawia yasiyo ya mviringo, ndani yake kuna vidokezo vidogo vyeusi",
         control="轮作、清除病残体，发病期喷施戊唑醇",
         control_sw="badilisha zao, ondoa mabaki ya ugonjwa, nyunyiza tebuconazole"),
    dict(id="citrus_greening", crop="柑橘", crop_sw="machungwa", name="黄龙病", name_sw="unyau wa njano wa michungwa",
         pathogen="韧皮部杆菌 Candidatus Liberibacter", pathogen_sw="bakteria Candidatus Liberibacter",
         symptom="叶片斑驳黄化，果实小而偏斜，树势逐年衰退",
         symptom_sw="majani yana madoa ya njano yaliyochanganyika, matunda ni madogo na yamepinda, mti hudhoofika mwaka hadi mwaka",
         control="使用无病苗、防治木虱、及时挖除病株",
         control_sw="tumia miche safi, dhibiti wadudu wa kueneza, ng'oa mimea migonjwa"),
    dict(id="citrus_scab", crop="柑橘", crop_sw="machungwa", name="疮痂病", name_sw="madoa ya ngozi ya machungwa",
         pathogen="柑橘痂圆孢 Elsinoe fawcettii", pathogen_sw="kuvu Elsinoe fawcettii",
         symptom="果皮与嫩叶出现木栓化突起斑，果面粗糙",
         symptom_sw="ngozi ya tunda na majani machanga vina vidonda vigumu vilivyojitokeza, uso wa tunda unakuwa mkwaruzo",
         control="剪除病枝、改善通风，发病期喷施铜制剂",
         control_sw="kata matawi ya ugonjwa, ongeza upepo, nyunyiza dawa ya shaba"),
    dict(id="cotton_verticillium_wilt", crop="棉花", crop_sw="pamba", name="黄萎病", name_sw="mnyauko wa njano wa pamba",
         pathogen="大丽轮枝菌 Verticillium dahliae", pathogen_sw="kuvu Verticillium dahliae",
         symptom="叶片呈掌状黄化，叶脉间先黄，后期脱落",
         symptom_sw="majani yanageuka njano kwa umbo la kiganja, kati ya mishipa huanza njano, baadaye huanguka",
         control="轮作、增施有机肥、选用抗病品种",
         control_sw="badilisha zao, ongeza mbolea ya samadi, tumia mbegu sugu"),
]

NEW_CHEM = ("procymidone", "腐霉利", "procymidone")

KIND = {
    "rice_false_smut": "smut", "rice_brown_spot": "spot", "rice_bacterial_streak": "spot",
    "maize_southern_blight": "spot", "maize_stalk_rot": "wilt",
    "tomato_gray_mold": "mold", "tomato_leaf_mold": "mold",
    "potato_early_blight": "spot", "potato_ring_rot": "wilt",
    "banana_yellow_sigatoka": "spot", "banana_bunchy_top": "mosaic",
    "wheat_fusarium_head_blight": "mold", "wheat_septoria": "spot",
    "citrus_greening": "wilt", "citrus_scab": "spot",
    "cotton_verticillium_wilt": "wilt",
}
CHEMS = {
    "rice_false_smut": ["tebuconazole"], "rice_brown_spot": ["carbendazim"],
    "rice_bacterial_streak": [], "maize_southern_blight": ["mancozeb"],
    "maize_stalk_rot": [], "tomato_gray_mold": ["procymidone"],
    "tomato_leaf_mold": ["chlorothalonil"], "potato_early_blight": ["mancozeb"],
    "potato_ring_rot": [], "banana_yellow_sigatoka": ["propiconazole"],
    "banana_bunchy_top": [], "wheat_fusarium_head_blight": ["carbendazim"],
    "wheat_septoria": ["tebuconazole"], "citrus_greening": [], "citrus_scab": ["copper"],
    "cotton_verticillium_wilt": [],
}


def fmt(d):
    """把 dict 格式化成 corpus.py 里同样的多行写法。"""
    order = ["id", "crop", "crop_sw", "name", "name_sw", "pathogen", "pathogen_sw",
             "symptom", "symptom_sw", "control", "control_sw"]
    lines = ['    dict(id="{}", crop="{}", crop_sw="{}", name="{}", name_sw="{}",'.format(
        d["id"], d["crop"], d["crop_sw"], d["name"], d["name_sw"])]
    for k in ("pathogen", "pathogen_sw", "symptom", "symptom_sw", "control", "control_sw"):
        lines.append('         {}="{}",'.format(k, d[k]))
    lines[-1] = lines[-1].rstrip(",")
    lines[-1] += "),"
    return "\n".join(lines)


def main():
    src = io.open(CORPUS, encoding="utf-8").read()
    if "rice_false_smut" in src:
        print("corpus.py 已包含扩充条目，跳过")
    else:
        block = "\n".join(fmt(d) for d in EXTRA)
        # 在 DISEASES 列表结束的 "]" 前插入
        idx = src.index("]\n\n# 噪声文档")
        src = src[:idx] + block + "\n" + src[idx:]
        io.open(CORPUS, "w", encoding="utf-8").write(src)
        print("已向 corpus.py 追加", len(EXTRA), "条病害")

    kg = io.open(KGDATA, encoding="utf-8").read()
    if "rice_false_smut" in kg:
        print("kgdata.py 已包含扩充映射，跳过")
    else:
        # 1) 症状类别
        kg = kg.replace('    "onion_purple_blotch": "spot",\n}',
                        '    "onion_purple_blotch": "spot",\n' +
                        "".join('    "{}": "{}",\n'.format(k, v) for k, v in KIND.items()) + "}")
        # 2) 药剂
        kg = kg.replace('    "onion_purple_blotch": ["chlorothalonil"],\n}',
                        '    "onion_purple_blotch": ["chlorothalonil"],\n' +
                        "".join('    "{}": {},\n'.format(k, repr(v).replace("'", '"'))
                                for k, v in CHEMS.items()) + "}")
        # 3) 新药剂 procymidone
        kg = kg.replace('    ("copper", "铜制剂", "dawa ya shaba"),\n]',
                        '    ("copper", "铜制剂", "dawa ya shaba"),\n'
                        '    ("procymidone", "腐霉利", "procymidone"),\n]')
        io.open(KGDATA, "w", encoding="utf-8").write(kg)
        print("已补齐 kgdata.py 的三张表")


if __name__ == "__main__":
    main()
