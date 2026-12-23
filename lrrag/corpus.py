# -*- coding: utf-8 -*-
"""双语小型知识库（中文 zh ↔ 斯瓦希里语 sw）。

为什么选斯瓦希里语？
  * 使用人口约 2 亿（母语约 1600 万），但在主流 NLP 语料里占比极低，
    属于典型的**低资源语言**（LRL）；
  * 它是黏着语（agglutinative），词形变化丰富，字符级/词级特征都稀疏，
    正好放大"单语检索匹配不上、跨语言语义对齐差"的问题。

数据说明（重要，报告中同样声明）：
  本文件里的双语条目是**教学用示例平行语料**，由作物—病害的农学知识点
  中英/中文表述整理后转写成斯瓦希里语短句，用于构造受控实验；它不是语言
  学意义上的权威语料。真实落地时应替换为真实平行语料（如 OPUS / NLLB 种子数据）。
  这样做的目的是：让整个实验**完全离线、可复现**，任何人都能重跑出同样的数字。

知识库组成：
  * 24 条"病害说明文档"（中文 + 斯瓦希里语各一份，互为平行句对）
  * 8 条"噪声文档"（只讲施肥/灌溉/气象，与病害无关，用来模拟小知识库的噪声）
  * 每条病害 3 个问题（症状 / 防治 / 病原）× 2 种语言 = 144 个问题
"""

# ------------------------------------------------------------------ 原始知识

# 字段：id, 作物(中/斯), 病害(中/斯), 病原(中/斯), 症状(中/斯), 防治(中/斯)
DISEASES = [
    dict(id="rice_blast", crop="水稻", crop_sw="mpunga", name="稻瘟病", name_sw="ukungu wa mpunga",
         pathogen="稻瘟病菌 Magnaporthe oryzae", pathogen_sw="kuvu Magnaporthe oryzae",
         symptom="叶片出现梭形病斑，中央灰白、边缘褐色，穗颈变黑后容易折断",
         symptom_sw="majani yana madoa ya umbo la kioo, katikati meupe na pembezoni kahawia, shingo la suke linakuwa jeusi",
         control="选用抗病品种、播前种子消毒，发病初期喷施三环唑或稻瘟灵",
         control_sw="tumia mbegu sugu, safisha mbegu kabla ya kupanda, nyunyiza tricyclazole mwanzoni mwa ugonjwa"),
    dict(id="rice_sheath_blight", crop="水稻", crop_sw="mpunga", name="纹枯病", name_sw="kuoza kwa shina la mpunga",
         pathogen="立枯丝核菌 Rhizoctonia solani", pathogen_sw="kuvu Rhizoctonia solani",
         symptom="基部叶鞘出现云纹状病斑，向上蔓延，严重时植株倒伏",
         symptom_sw="kwenye shina la chini kuna madoa ya mawingu, yanaenea juu, na mmea huanguka",
         control="降低田间湿度、合理密植，发病期喷施井冈霉素",
         control_sw="punguza unyevu shambani, panda kwa nafasi sahihi, nyunyiza validamycin"),
    dict(id="rice_bacterial_blight", crop="水稻", crop_sw="mpunga", name="白叶枯病", name_sw="unyau wa majani ya mpunga",
         pathogen="稻黄单胞菌 Xanthomonas oryzae", pathogen_sw="bakteria Xanthomonas oryzae",
         symptom="叶尖和叶缘出现黄白色条斑，逐渐向内扩展",
         symptom_sw="ncha na pembe za jani zina mistari meupe ya njano, inaenea kuelekea ndani",
         control="选用抗病品种、避免串灌漫灌、清除病残体",
         control_sw="tumia mbegu sugu, epuka kumwagilia kwa mafuriko, ondoa mabaki ya ugonjwa"),
    dict(id="maize_leaf_blight", crop="玉米", crop_sw="mahindi", name="大斑病", name_sw="madoa makubwa ya majani ya mahindi",
         pathogen="大斑凸脐蠕孢 Exserohilum turcicum", pathogen_sw="kuvu Exserohilum turcicum",
         symptom="叶片出现长梭形褐色大斑，病斑上有黑色霉层",
         symptom_sw="majani yana madoa makubwa ya kahawia yenye umbo la kioo, juu yake kuna vumbi jeusi",
         control="轮作换茬、清除病残体，发病初期喷施戊唑醇",
         control_sw="badilisha zao, ondoa mabaki, nyunyiza tebuconazole mwanzoni"),
    dict(id="maize_rust", crop="玉米", crop_sw="mahindi", name="锈病", name_sw="kutu ya mahindi",
         pathogen="玉米多堆柄锈菌 Puccinia polysora", pathogen_sw="kuvu Puccinia polysora",
         symptom="叶片两面散生褐色突起疱斑，破裂后散出铁锈色粉末",
         symptom_sw="majani yana vibonge vidogo vya kahawia pande zote, vikipasuka vinatoa unga wa rangi ya kutu",
         control="选用抗病品种、增施钾肥，发病期喷施三唑酮",
         control_sw="tumia mbegu sugu, ongeza mbolea ya potasiamu, nyunyiza triadimefon"),
    dict(id="tomato_late_blight", crop="番茄", crop_sw="nyanya", name="晚疫病", name_sw="ukungu wa nyanya",
         pathogen="致病疫霉 Phytophthora infestans", pathogen_sw="kuvu Phytophthora infestans",
         symptom="叶缘出现水浸状暗绿斑，潮湿时背面生白霉，果实出现褐色硬斑",
         symptom_sw="pembe za jani zina madoa ya kijani kibichi yenye maji, unyevu ukiwepo nyuma kuna ukungu mweupe, matunda yana madoa magumu ya kahawia",
         control="降低棚内湿度、及时整枝打叶，发病前喷施烯酰吗啉",
         control_sw="punguza unyevu chini ya kitalu, pogoa matawi, nyunyiza dimethomorph kabla ya ugonjwa"),
    dict(id="tomato_early_blight", crop="番茄", crop_sw="nyanya", name="早疫病", name_sw="madoa ya kahawia ya nyanya",
         pathogen="茄链格孢 Alternaria solani", pathogen_sw="kuvu Alternaria solani",
         symptom="下部老叶出现同心轮纹褐色斑，逐渐向上部叶片发展",
         symptom_sw="majani ya chini yana madoa ya kahawia yenye mistari ya mviringo, yanaenea juu",
         control="轮作、清除病叶，发病初期喷施苯醚甲环唑",
         control_sw="badilisha zao, ondoa majani ya ugonjwa, nyunyiza difenoconazole"),
    dict(id="potato_late_blight", crop="马铃薯", crop_sw="viazi", name="晚疫病", name_sw="ukungu wa viazi",
         pathogen="致病疫霉 Phytophthora infestans", pathogen_sw="kuvu Phytophthora infestans",
         symptom="叶尖出现暗褐色水浸状斑，块茎表面出现褐色凹陷斑",
         symptom_sw="ncha za majani zina madoa ya kahawia yenye maji, viazi vina madoa ya kahawia yaliyozama",
         control="选用脱毒种薯、起垄栽培，发病期喷施氟啶胺",
         control_sw="tumia viazi safi vya kupanda, panda kwa matuta, nyunyiza fluazinam"),
    dict(id="banana_wilt", crop="香蕉", crop_sw="ndizi", name="枯萎病", name_sw="mnyauko wa ndizi",
         pathogen="尖孢镰刀菌 Fusarium oxysporum", pathogen_sw="kuvu Fusarium oxysporum",
         symptom="下部叶片自叶缘向内黄化，假茎纵剖可见褐色维管束",
         symptom_sw="majani ya chini yanageuka njano kuanzia pembe, shina likikatwa kwa urefu linaonyesha mishipa ya kahawia",
         control="选用抗病品种、轮作、病株就地销毁，土壤撒施石灰",
         control_sw="tumia mbegu sugu, badilisha zao, choma mmea mgonjwa, weka chokaa kwenye udongo"),
    dict(id="banana_sigatoka", crop="香蕉", crop_sw="ndizi", name="黑星病", name_sw="madoa meusi ya ndizi",
         pathogen="香蕉黑星菌 Pseudocercospora fijiensis", pathogen_sw="kuvu Pseudocercospora fijiensis",
         symptom="叶片出现细长黑色条斑，后期连片枯死",
         symptom_sw="majani yana mistari myeusi nyembamba, baadaye yanakauka kwa makundi",
         control="加强通风、清除病叶，发病期喷施丙环唑",
         control_sw="ongeza upepo, ondoa majani ya ugonjwa, nyunyiza propiconazole"),
    dict(id="coffee_rust", crop="咖啡", crop_sw="kahawa", name="叶锈病", name_sw="kutu ya majani ya kahawa",
         pathogen="咖啡驼孢锈菌 Hemileia vastatrix", pathogen_sw="kuvu Hemileia vastatrix",
         symptom="叶背出现橙黄色粉末状疱斑，叶片早落",
         symptom_sw="nyuma ya jani kuna madoa ya unga wa njano ya machungwa, majani huanguka mapema",
         control="合理遮阴、平衡施肥，发病期喷施三唑类杀菌剂",
         control_sw="weka kivuli cha kutosha, tumia mbolea kwa usawa, nyunyiza dawa ya triazole"),
    dict(id="cotton_wilt", crop="棉花", crop_sw="pamba", name="枯萎病", name_sw="mnyauko wa pamba",
         pathogen="尖孢镰刀菌 Fusarium oxysporum", pathogen_sw="kuvu Fusarium oxysporum",
         symptom="叶片自下而上黄化萎蔫，维管束变褐",
         symptom_sw="majani yanageuka njano na kunyauka kuanzia chini, mishipa inakuwa kahawia",
         control="选用抗病品种、水旱轮作、增施有机肥",
         control_sw="tumia mbegu sugu, badilisha zao kwa mpunga, ongeza mbolea ya samadi"),
    dict(id="cassava_mosaic", crop="木薯", crop_sw="mihogo", name="花叶病", name_sw="batobato wa mihogo",
         pathogen="非洲木薯花叶病毒 ACMV", pathogen_sw="virusi ACMV",
         symptom="叶片出现黄绿相间的花叶斑驳，叶片变形皱缩",
         symptom_sw="majani yana madoa ya njano na kijani yaliyochanganyika, majani yanapinda na kukunjamana",
         control="使用脱毒种茎、防治烟粉虱、拔除病株",
         control_sw="tumia miche safi, dhibiti inzi weupe, ng'oa mimea migonjwa"),
    dict(id="groundnut_leaf_spot", crop="花生", crop_sw="karanga", name="叶斑病", name_sw="madoa ya majani ya karanga",
         pathogen="球座菌 Cercosporidium personatum", pathogen_sw="kuvu Cercosporidium personatum",
         symptom="叶片出现圆形黑褐色病斑，周围有黄晕",
         symptom_sw="majani yana madoa ya mviringo ya kahawia nyeusi yenye mzunguko wa njano",
         control="轮作、深翻、发病初期喷施代森锰锌",
         control_sw="badilisha zao, lima kwa kina, nyunyiza mancozeb mwanzoni"),
    dict(id="sorghum_anthracnose", crop="高粱", crop_sw="mtama", name="炭疽病", name_sw="kuoza kwa mtama",
         pathogen="禾生炭疽菌 Colletotrichum graminicola", pathogen_sw="kuvu Colletotrichum graminicola",
         symptom="叶片和茎秆出现椭圆形红褐色斑，中央生黑色小点",
         symptom_sw="majani na shina vina madoa ya mviringo ya kahawia, katikati vina vidokezo vidogo vyeusi",
         control="种子处理、轮作、清除病残体",
         control_sw="tibu mbegu, badilisha zao, ondoa mabaki ya ugonjwa"),
    dict(id="wheat_powdery_mildew", crop="小麦", crop_sw="ngano", name="白粉病", name_sw="ukungu mweupe wa ngano",
         pathogen="禾本科布氏白粉菌 Blumeria graminis", pathogen_sw="kuvu Blumeria graminis",
         symptom="叶片表面覆盖白色粉状霉层，后期变灰褐色",
         symptom_sw="uso wa jani unafunikwa na unga mweupe, baadaye unakuwa kijivu",
         control="控制氮肥用量、合理密植，发病期喷施戊唑醇",
         control_sw="punguza mbolea ya nitrojeni, panda kwa nafasi sahihi, nyunyiza tebuconazole"),
    dict(id="wheat_stripe_rust", crop="小麦", crop_sw="ngano", name="条锈病", name_sw="kutu ya mistari ya ngano",
         pathogen="条形柄锈菌 Puccinia striiformis", pathogen_sw="kuvu Puccinia striiformis",
         symptom="叶片上出现沿叶脉排列的鲜黄色条状疱斑",
         symptom_sw="majani yana vibonge vya njano vilivyopangwa kwa mistari kando ya mishipa",
         control="选用抗病品种、适期晚播，发病期喷施三唑酮",
         control_sw="tumia mbegu sugu, panda kwa wakati, nyunyiza triadimefon"),
    dict(id="soybean_mosaic", crop="大豆", crop_sw="soya", name="花叶病毒病", name_sw="batobato wa soya",
         pathogen="大豆花叶病毒 SMV", pathogen_sw="virusi SMV",
         symptom="叶片皱缩变形，出现黄绿花叶，结荚稀少",
         symptom_sw="majani yanakunjamana, yana madoa ya njano na kijani, maganda ni machache",
         control="使用无毒种子、防治蚜虫、拔除病株",
         control_sw="tumia mbegu safi, dhibiti vidukari, ng'oa mimea migonjwa"),
    dict(id="citrus_canker", crop="柑橘", crop_sw="machungwa", name="溃疡病", name_sw="vidonda vya machungwa",
         pathogen="地毯草黄单胞菌 Xanthomonas citri", pathogen_sw="bakteria Xanthomonas citri",
         symptom="叶片和果实出现木栓化火山口状病斑，周围有黄晕",
         symptom_sw="majani na matunda vina vidonda vigumu vyenye mzunguko wa njano",
         control="剪除病枝、防治潜叶蛾、喷施铜制剂",
         control_sw="kata matawi ya ugonjwa, dhibiti nondo wa majani, nyunyiza dawa ya shaba"),
    dict(id="tea_blister_blight", crop="茶树", crop_sw="chai", name="茶饼病", name_sw="uvimbe wa majani ya chai",
         pathogen="坏损外担菌 Exobasidium vexans", pathogen_sw="kuvu Exobasidium vexans",
         symptom="嫩叶出现淡红色透明斑点，背面隆起呈饼状",
         symptom_sw="majani machanga yana madoa mekundu ya wazi, nyuma yanavimba kama keki",
         control="分批采摘、通风降湿，发病期喷施多菌灵",
         control_sw="chuma kwa awamu, ongeza upepo na punguza unyevu, nyunyiza carbendazim"),
    dict(id="sugarcane_smut", crop="甘蔗", crop_sw="miwa", name="黑穗病", name_sw="kichwa cheusi cha miwa",
         pathogen="甘蔗鞭黑粉菌 Sporisorium scitamineum", pathogen_sw="kuvu Sporisorium scitamineum",
         symptom="茎顶抽出黑色鞭状卷须，植株矮化",
         symptom_sw="kilele cha shina kinatoa mkia mweusi kama mjeledi, mmea unabaki mfupi",
         control="选用健康种茎、温汤浸种、拔除病株",
         control_sw="tumia miche mizuri, loweka kwa maji ya moto, ng'oa mimea migonjwa"),
    dict(id="grape_downy_mildew", crop="葡萄", crop_sw="zabibu", name="霜霉病", name_sw="ukungu wa zabibu",
         pathogen="葡萄生单轴霉 Plasmopara viticola", pathogen_sw="kuvu Plasmopara viticola",
         symptom="叶片正面出现油渍状黄斑，背面生白色霜状霉",
         symptom_sw="uso wa jani una madoa ya njano yenye mafuta, nyuma kuna ukungu mweupe",
         control="改善通风、清除病叶，发病前喷施波尔多液",
         control_sw="ongeza upepo, ondoa majani ya ugonjwa, nyunyiza Bordeaux kabla ya ugonjwa"),
    dict(id="pepper_bacterial_wilt", crop="辣椒", crop_sw="pilipili", name="青枯病", name_sw="mnyauko wa kijani wa pilipili",
         pathogen="青枯雷尔氏菌 Ralstonia solanacearum", pathogen_sw="bakteria Ralstonia solanacearum",
         symptom="植株白天萎蔫夜间恢复，后期整株青枯，茎内流出白色菌脓",
         symptom_sw="mmea hunyauka mchana na kupona usiku, baadaye hunyauka kabisa, shina linatoa ute mweupe",
         control="水旱轮作、调节土壤酸碱度、拔除病株",
         control_sw="badilisha zao kwa mpunga, rekebisha asidi ya udongo, ng'oa mimea migonjwa"),
    dict(id="onion_purple_blotch", crop="洋葱", crop_sw="vitunguu", name="紫斑病", name_sw="madoa ya zambarau ya vitunguu",
         pathogen="葱链格孢 Alternaria porri", pathogen_sw="kuvu Alternaria porri",
         symptom="叶片出现紫褐色椭圆形斑，后期病斑上生黑色霉层",
         symptom_sw="majani yana madoa ya mviringo ya zambarau, baadaye juu yake kuna vumbi jeusi",
         control="轮作、清除病残体，发病初期喷施百菌清",
         control_sw="badilisha zao, ondoa mabaki, nyunyiza chlorothalonil mwanzoni"),
    dict(id="rice_false_smut", crop="水稻", crop_sw="mpunga", name="稻曲病", name_sw="uvimbe wa punje za mpunga",
         pathogen="稻绿核菌 Ustilaginoidea virens",
         pathogen_sw="kuvu Ustilaginoidea virens",
         symptom="部分谷粒膨大成墨绿色孢子球，穗部被菌丝缠结",
         symptom_sw="punje chache zinavimba na kuwa mipira ya kijani iliyokolea, suke linafungwa na ukungu",
         control="选用抗病品种、合理施肥避免偏施氮肥，发病初期喷施戊唑醇",
         control_sw="tumia mbegu sugu, tumia mbolea kwa kiasi usizidishe nitrojeni, nyunyiza tebuconazole mwanzoni"),
    dict(id="rice_brown_spot", crop="水稻", crop_sw="mpunga", name="胡麻斑病", name_sw="madoa ya kahawia ya mpunga",
         pathogen="稻平脐蠕孢 Bipolaris oryzae",
         pathogen_sw="kuvu Bipolaris oryzae",
         symptom="叶片出现椭圆形褐色小斑，外围有明显黄晕",
         symptom_sw="majani yana madoa madogo ya kahawia yenye umbo la mviringo, pembezoni kuna mzunguko wa njano",
         control="增施钾肥、播前种子消毒，发病期喷施多菌灵",
         control_sw="ongeza mbolea ya potasiamu, safisha mbegu kabla ya kupanda, nyunyiza carbendazim"),
    dict(id="rice_bacterial_streak", crop="水稻", crop_sw="mpunga", name="细菌性条斑病", name_sw="mistari ya bakteria ya mpunga",
         pathogen="稻黄单胞菌条斑致病变种 Xanthomonas oryzae pv. oryzicola",
         pathogen_sw="bakteria Xanthomonas oryzae pv. oryzicola",
         symptom="叶脉间出现水浸状狭条斑，湿度大时渗出蜜黄色菌脓",
         symptom_sw="kati ya mishipa ya jani kuna mistari nyembamba yenye maji, unyevu ukiwa mwingi unatoa ute wa njano",
         control="清除病残体、避免串灌漫灌、选用抗病品种",
         control_sw="ondoa mabaki ya ugonjwa, epuka kumwagilia kwa mafuriko, tumia mbegu sugu"),
    dict(id="maize_southern_blight", crop="玉米", crop_sw="mahindi", name="小斑病", name_sw="madoa madogo ya majani ya mahindi",
         pathogen="玉蜀黍平脐蠕孢 Bipolaris maydis",
         pathogen_sw="kuvu Bipolaris maydis",
         symptom="叶片出现椭圆形黄褐色小斑，边缘呈紫褐色",
         symptom_sw="majani yana madoa madogo ya njano-kahawia, ukingo wake ni wa zambarau",
         control="轮作换茬、清除病残体，发病初期喷施代森锰锌",
         control_sw="badilisha zao, ondoa mabaki ya ugonjwa, nyunyiza mancozeb mwanzoni"),
    dict(id="maize_stalk_rot", crop="玉米", crop_sw="mahindi", name="茎腐病", name_sw="kuoza kwa shina la mahindi",
         pathogen="禾谷镰刀菌 Fusarium graminearum",
         pathogen_sw="kuvu Fusarium graminearum",
         symptom="茎基部变褐软腐，植株提早枯死易倒伏",
         symptom_sw="msingi wa shina unakuwa kahawia na kuoza, mmea unakauka mapema na huanguka",
         control="合理密植、增施钾肥、清除病残体",
         control_sw="panda kwa nafasi sahihi, ongeza mbolea ya potasiamu, ondoa mabaki ya ugonjwa"),
    dict(id="tomato_gray_mold", crop="番茄", crop_sw="nyanya", name="灰霉病", name_sw="ukungu wa kijivu wa nyanya",
         pathogen="灰葡萄孢 Botrytis cinerea",
         pathogen_sw="kuvu Botrytis cinerea",
         symptom="果实与叶片出现水浸状软腐，表面生厚层灰色霉",
         symptom_sw="matunda na majani yana madoa yenye maji na kuoza, juu yake kuna ukungu mnene wa kijivu",
         control="降低棚内湿度、及时摘除病叶病果，喷施腐霉利",
         control_sw="punguza unyevu chini ya kitalu, ondoa majani na matunda ya ugonjwa, nyunyiza procymidone"),
    dict(id="tomato_leaf_mold", crop="番茄", crop_sw="nyanya", name="叶霉病", name_sw="ukungu wa majani ya nyanya",
         pathogen="黄褐孢霉 Passalora fulva",
         pathogen_sw="kuvu Passalora fulva",
         symptom="叶背生灰紫色绒状霉层，叶正面出现边界不清的黄斑",
         symptom_sw="nyuma ya jani kuna ukungu wa kijivu-zambarau, uso wa jani una madoa ya njano yasiyo na ukingo wazi",
         control="加强通风降湿、清除病叶，发病期喷施百菌清",
         control_sw="ongeza upepo na punguza unyevu, ondoa majani ya ugonjwa, nyunyiza chlorothalonil"),
    dict(id="potato_early_blight", crop="马铃薯", crop_sw="viazi", name="早疫病", name_sw="madoa ya mapema ya viazi",
         pathogen="茄链格孢 Alternaria solani",
         pathogen_sw="kuvu Alternaria solani",
         symptom="下部叶片出现同心轮纹褐色斑，逐渐向上蔓延",
         symptom_sw="majani ya chini yana madoa ya kahawia yenye mistari ya mviringo, yanaenea juu",
         control="轮作换茬、清除病残体，发病初期喷施代森锰锌",
         control_sw="badilisha zao, ondoa mabaki ya ugonjwa, nyunyiza mancozeb mwanzoni"),
    dict(id="potato_ring_rot", crop="马铃薯", crop_sw="viazi", name="环腐病", name_sw="kuoza kwa mzunguko wa viazi",
         pathogen="密执安棒杆菌 Clavibacter michiganensis",
         pathogen_sw="bakteria Clavibacter michiganensis",
         symptom="块茎维管束呈环状腐烂，挤压可从脐部溢出乳白色菌脓",
         symptom_sw="mishipa ya viazi inaharibika kwa mzunguko, ukikamua unatoka ute mweupe",
         control="使用无病种薯、切刀消毒、轮作",
         control_sw="tumia viazi safi vya kupanda, safisha kisu cha kukata, badilisha zao"),
    dict(id="banana_yellow_sigatoka", crop="香蕉", crop_sw="ndizi", name="黄叶斑病", name_sw="madoa ya njano ya ndizi",
         pathogen="香蕉尾孢 Pseudocercospora musae",
         pathogen_sw="kuvu Pseudocercospora musae",
         symptom="叶片出现黄色细条斑，后期变褐连片",
         symptom_sw="majani yana mistari nyembamba ya njano, baadaye inakuwa kahawia na kuungana",
         control="清除病叶、加强通风，发病期喷施丙环唑",
         control_sw="ondoa majani ya ugonjwa, ongeza upepo, nyunyiza propiconazole"),
    dict(id="banana_bunchy_top", crop="香蕉", crop_sw="ndizi", name="束顶病", name_sw="ugonjwa wa kilele kifupi cha ndizi",
         pathogen="香蕉束顶病毒 BBTV",
         pathogen_sw="virusi BBTV",
         symptom="新叶变短变窄并直立成束，叶脉出现深绿色条纹",
         symptom_sw="majani mapya yanakuwa mafupi na membamba yakisimama kama kifungu, mishipa ina mistari ya kijani iliyokolea",
         control="使用无毒组培苗、防治蚜虫、拔除病株",
         control_sw="tumia miche safi ya maabara, dhibiti vidukari, ng'oa mimea migonjwa"),
    dict(id="wheat_fusarium_head_blight", crop="小麦", crop_sw="ngano", name="赤霉病", name_sw="ukungu wa suke la ngano",
         pathogen="禾谷镰刀菌 Fusarium graminearum",
         pathogen_sw="kuvu Fusarium graminearum",
         symptom="小穗枯白，潮湿时基部生粉红色霉层，籽粒皱缩",
         symptom_sw="masuke madogo yanakauka na kuwa meupe, unyevu ukiwepo kuna ukungu wa rangi ya pinki, punje zinakunywa",
         control="轮作、适期播种，扬花期喷施多菌灵",
         control_sw="badilisha zao, panda kwa wakati, nyunyiza carbendazim wakati wa kutoa maua"),
    dict(id="wheat_septoria", crop="小麦", crop_sw="ngano", name="叶枯病", name_sw="madoa ya majani ya ngano",
         pathogen="小麦叶枯病菌 Zymoseptoria tritici",
         pathogen_sw="kuvu Zymoseptoria tritici",
         symptom="叶片出现不规则褐色斑，斑内散生黑色小粒点",
         symptom_sw="majani yana madoa ya kahawia yasiyo ya mviringo, ndani yake kuna vidokezo vidogo vyeusi",
         control="轮作、清除病残体，发病期喷施戊唑醇",
         control_sw="badilisha zao, ondoa mabaki ya ugonjwa, nyunyiza tebuconazole"),
    dict(id="citrus_greening", crop="柑橘", crop_sw="machungwa", name="黄龙病", name_sw="unyau wa njano wa michungwa",
         pathogen="韧皮部杆菌 Candidatus Liberibacter",
         pathogen_sw="bakteria Candidatus Liberibacter",
         symptom="叶片斑驳黄化，果实小而偏斜，树势逐年衰退",
         symptom_sw="majani yana madoa ya njano yaliyochanganyika, matunda ni madogo na yamepinda, mti hudhoofika mwaka hadi mwaka",
         control="使用无病苗、防治木虱、及时挖除病株",
         control_sw="tumia miche safi, dhibiti wadudu wa kueneza, ng'oa mimea migonjwa"),
    dict(id="citrus_scab", crop="柑橘", crop_sw="machungwa", name="疮痂病", name_sw="madoa ya ngozi ya machungwa",
         pathogen="柑橘痂圆孢 Elsinoe fawcettii",
         pathogen_sw="kuvu Elsinoe fawcettii",
         symptom="果皮与嫩叶出现木栓化突起斑，果面粗糙",
         symptom_sw="ngozi ya tunda na majani machanga vina vidonda vigumu vilivyojitokeza, uso wa tunda unakuwa mkwaruzo",
         control="剪除病枝、改善通风，发病期喷施铜制剂",
         control_sw="kata matawi ya ugonjwa, ongeza upepo, nyunyiza dawa ya shaba"),
    dict(id="cotton_verticillium_wilt", crop="棉花", crop_sw="pamba", name="黄萎病", name_sw="mnyauko wa njano wa pamba",
         pathogen="大丽轮枝菌 Verticillium dahliae",
         pathogen_sw="kuvu Verticillium dahliae",
         symptom="叶片呈掌状黄化，叶脉间先黄，后期脱落",
         symptom_sw="majani yanageuka njano kwa umbo la kiganja, kati ya mishipa huanza njano, baadaye huanguka",
         control="轮作、增施有机肥、选用抗病品种",
         control_sw="badilisha zao, ongeza mbolea ya samadi, tumia mbegu sugu"),
]

# 噪声文档：只讲农事操作，与病害无关。小知识库检索时的典型干扰项。
NOISE_DOCS = [
    ("水稻氮肥施用要点：分蘖期每亩追施尿素 8 至 10 公斤，穗期视叶色补施。",
     "Mbolea ya nitrojeni kwa mpunga: wakati wa kuchipua tumia kilo 8 hadi 10 za urea kwa ekari, wakati wa suke ongeza kwa kuangalia rangi ya majani."),
    ("玉米灌溉建议：拔节期需水量大，保持土壤湿润但不积水。",
     "Umwagiliaji wa mahindi: kipindi cha kukua kunahitaji maji mengi, udongo uwe na unyevu lakini usiwe na mafuriko."),
    ("番茄整枝打杈：保留主干单蔓，及时摘除侧芽，改善通风透光。",
     "Kupogoa nyanya: acha shina moja kuu, ondoa machipukizi mapema ili kuongeza upepo na mwanga."),
    ("马铃薯贮藏条件：温度 4 摄氏度、相对湿度 85% 左右，避光保存。",
     "Hifadhi ya viazi: joto la nyuzi 4, unyevu wa asilimia 85, weka mbali na mwanga."),
    ("香蕉蕉园排水：雨季前疏通沟渠，防止根系长时间浸水。",
     "Mifereji ya shamba la ndizi: safisha mifereji kabla ya msimu wa mvua, epuka mizizi kukaa ndani ya maji."),
    ("咖啡遮阴树管理：保持 40% 左右遮阴度，定期修剪遮阴树枝条。",
     "Usimamizi wa miti ya kivuli kwa kahawa: weka kivuli cha asilimia 40, pogoa matawi kwa vipindi."),
    ("棉花合理密植：行距 60 厘米、株距 25 厘米，保证田间通风。",
     "Kupanda pamba kwa nafasi sahihi: umbali wa safu sentimeta 60, kati ya mimea sentimeta 25."),
    ("茶园采摘标准：一芽一叶或一芽二叶，春茶分批勤采。",
     "Kiwango cha kuchuma chai: chipukizi kimoja na jani moja au majani mawili, chuma mara kwa mara."),
]

# ------------------------------------------------------------------ 问题模板

ASPECTS = ["symptom", "control", "pathogen"]
ASPECT_ZH = {"symptom": "症状", "control": "防治", "pathogen": "病原"}
ASPECT_SW = {"symptom": "dalili", "control": "kudhibiti", "pathogen": "chanzo"}

TPL_ZH = {
    "symptom": ["{crop}的{name}有什么症状？", "{name}发病时田间表现是什么样？", "{crop}{name}怎么识别？"],
    "control": ["{name}怎么防治？", "{crop}发生{name}应该怎么处理？", "如何控制{name}的蔓延？"],
    "pathogen": ["{name}由什么引起？", "{crop}{name}的病原是什么？", "引起{name}的病原菌是什么？"],
}
TPL_SW = {
    "symptom": ["Dalili za {name} ni zipi?", "Ugonjwa wa {name} unaonekanaje shambani?", "Nitautambuaje {name}?"],
    "control": ["Nifanyeje kudhibiti {name}?", "Nikiguswa na {name} kwenye {crop} nifanye nini?", "Jinsi ya kuzuia kuenea kwa {name}?"],
    "pathogen": ["{name} husababishwa na nini?", "Chanzo cha {name} kwenye {crop} ni kipi?", "Kuvu au bakteria gani husababisha {name}?"],
}


def _doc_zh(d):
    return "{}{}（病原：{}）是{}上的重要病害。症状表现为{}。防治上应{}。".format(
        d["crop"], d["name"], d["pathogen"], d["crop"], d["symptom"], d["control"])


def _doc_sw(d):
    return "{} ni ugonjwa muhimu wa {}. Chanzo chake ni {}. Dalili zake ni {}; shambani {} . Kudhibiti: {}.".format(
        d["name_sw"], d["crop_sw"], d["pathogen_sw"], d["symptom_sw"], d["crop_sw"], d["control_sw"])


def build():
    """构造知识库、平行句对与问答测试集。

    关键设定（贴近真实低资源场景）：
      * **可检索的文档只有中文**（高资源语言），知识库规模很小（24 条 + 8 条噪声）；
      * 斯瓦希里语只出现在两处：① 编码器训练用的平行句对（少量平行资源，
        现实中可得的极少量翻译数据）；② 测试问题（用户用低资源语言提问）。
      * 也就是说：系统必须"用低资源语言的问句，检索中文文档"——这正是本文要解的问题。
    """
    docs, questions, terms, pairs = [], [], [], []

    for d in DISEASES:
        did = d["id"]
        terms += [(d["crop"], d["crop_sw"]), (d["name"], d["name_sw"]), (d["pathogen"], d["pathogen_sw"])]
        doc_zh = _doc_zh(d)
        doc_sw = _doc_sw(d)
        pairs.append((doc_zh, doc_sw))            # 段落级平行句对
        docs.append(dict(id="kb_" + did, lang="zh", did=did, kind="kb", text=doc_zh, d=d))

        for ai, aspect in enumerate(ASPECTS):
            gold = {"symptom": d["symptom"], "control": d["control"], "pathogen": d["pathogen"]}[aspect]
            gold_sw = {"symptom": d["symptom_sw"], "control": d["control_sw"], "pathogen": d["pathogen_sw"]}[aspect]
            qzh = TPL_ZH[aspect][ai % len(TPL_ZH[aspect])].format(crop=d["crop"], name=d["name"])
            qsw = TPL_SW[aspect][ai % len(TPL_SW[aspect])].format(crop=d["crop_sw"], name=d["name_sw"])
            pairs.append((qzh, qsw))              # 问句级平行句对
            questions.append(dict(id="zh_{}_{}".format(ai, did), lang="zh", did=did, aspect=aspect,
                                  text=qzh, gold=gold, gold_doc="kb_" + did))
            questions.append(dict(id="sw_{}_{}".format(ai, did), lang="sw", did=did, aspect=aspect,
                                  text=qsw, gold=gold, gold_sw=gold_sw, gold_doc="kb_" + did))

    for ni, (tz, ts) in enumerate(NOISE_DOCS):
        docs.append(dict(id="noise%d" % ni, lang="zh", did=None, kind="noise", text=tz, d=None))
        pairs.append((tz, ts))

    kb = dict(docs=docs, questions=questions, terms=terms, diseases=DISEASES, parallel_pairs=pairs)
    kb["fact_of"] = {d["id"]: d for d in DISEASES}
    return kb


def doc_facts(doc):
    """从文档里取出可核验的事实三元组（供事实一致性校验分支使用）。"""
    if not doc.get("did"):
        return None
    d = doc["d"]
    return dict(did=d["id"], crop=d["crop"], name=d["name"],
                symptom=d["symptom"], control=d["control"], pathogen=d["pathogen"],
                symptom_sw=d["symptom_sw"], control_sw=d["control_sw"], pathogen_sw=d["pathogen_sw"])


def stats(kb):
    return dict(
        kb_docs=sum(1 for d in kb["docs"] if d["kind"] == "kb"),
        noise_docs=sum(1 for d in kb["docs"] if d["kind"] == "noise"),
        diseases=len(kb["diseases"]),
        questions=len(kb["questions"]),
        parallel_pairs=len(kb["parallel_pairs"]),
        terms=len(kb["terms"]),
    )


if __name__ == "__main__":
    kb = build()
    print("知识库统计：", stats(kb))
    print("可检索文档(zh)：", kb["docs"][0]["text"])
    print("平行句对(sw)：", kb["parallel_pairs"][0][1])
    print("问题(zh)：", kb["questions"][0]["text"], "| gold:", kb["questions"][0]["gold"])
    print("问题(sw)：", kb["questions"][1]["text"], "| gold:", kb["questions"][1]["gold_sw"])
