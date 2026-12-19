"""Final timeline plan for the 4-minute 纸上生花 showcase video (round 3).

Round-3 flow: non-human peacock baseline + semantic folding, optional native
medallion mode with analyzer, FLUX.2 klein realistic image-to-papercut, compact
traditional AI img2papercut (dog + canal), and one real cat papercut for all
interaction demos (plum-blossom pattern, simple complement yin-yang).

Each clip: (name, target_duration_seconds, fade_before_seconds).
fade_before == 0 means a hard cut (used for jump-cuts over real generation waits).
"""
FPS = 30
TOTAL_TARGET = 240.0

CLIPS = [
    ("card_intro", 4.17, 0.00),
    ("card_ch1", 1.65, 0.55),
    ("app1_prompt", 9.41, 0.55),
    ("app1_variants", 8.47, 0.00),
    ("app1_controls", 48.45, 0.00),
    ("app1_style_input", 4.66, 0.55),
    ("app1_style_result", 2.60, 0.00),
    ("card_compare", 5.60, 0.55),
    ("card_ch2", 1.65, 0.55),
    ("app2_native_input", 9.84, 0.55),
    ("app2_native_result", 6.75, 0.00),
    ("card_ch3", 1.65, 0.55),
    ("app3_real_input", 10.31, 0.55),
    ("app3_real_result1", 5.30, 0.00),
    ("card_ch4", 1.65, 0.55),
    ("app4_dog_input", 10.90, 0.55),
    ("app4_dog_result", 2.95, 0.00),
    ("app4_canal_input", 11.20, 0.55),
    ("app4_canal_result", 2.92, 0.00),
    ("card_ch5", 1.65, 0.55),
    ("app5_gen_input", 10.72, 0.55),
    ("app5_interact", 81.80, 0.00),
    ("card_outro", 3.40, 0.55),
]

CLIP_DURATION = {name: dur for name, dur, _ in CLIPS}
CLIP_FADE = {name: fade for name, _, fade in CLIPS}

TITLES = {
    "card_intro": "片头 · 纸上生花",
    "card_ch1": "01 文生剪纸（章节页）",
    "app1_prompt": "01 文生剪纸 · 孔雀富场景描述与四种子（输入）",
    "app1_variants": "01 文生剪纸 · 四张方案对比选优（结果）",
    "app1_controls": "01 文生剪纸 · 外轮廓/对称/六八十二折/方窗/无外框/镜像",
    "app1_style_input": "01 文生剪纸 · 切换现代极简风格（输入）",
    "app1_style_result": "01 文生剪纸 · 现代极简风格结果",
    "card_compare": "成形效果对比总结页（孔雀）",
    "card_ch2": "02 原生团花（可选新功能 章节页）",
    "app2_native_input": "02 原生团花 · 选择喜鹊登梅/提示词预览/两方案（输入）",
    "app2_native_result": "02 原生团花 · 生成结果/短标签/★估算推荐/检测报告",
    "card_ch3": "03 写实图生（FLUX.2 klein 新功能 章节页）",
    "app3_real_input": "03 写实图生 · 上传锦鲤照片/默认100%·12步（输入）",
    "app3_real_result1": "03 写实图生 · 100% 结果",
    "card_ch4": "04 图生剪纸（章节页）",
    "app4_dog_input": "04 图生剪纸 · 黑色小狗（上传与输入）",
    "app4_dog_result": "04 图生剪纸 · 黑色小狗（最终结果）",
    "app4_canal_input": "04 图生剪纸 · 水城运河（上传与输入）",
    "app4_canal_result": "04 图生剪纸 · 水城运河（最终结果）",
    "card_ch5": "05 交互精修（章节页）",
    "app5_gen_input": "05 交互精修 · 真实生成简洁花猫（输入）",
    "app5_interact": "05 交互精修 · 魔棒/梅花纹样/撤销重做/拉形/变换/纸色/图层/桥接/阴阳刻/预览导出",
    "card_outro": "总结 · 像原图 · 像剪纸 · 能剪出来",
}

CARD_KIND = {
    "card_intro": "intro",
    "card_ch1": "ch1", "card_ch2": "ch2", "card_ch3": "ch3", "card_ch4": "ch4", "card_ch5": "ch5",
    "card_compare": "compare",
    "card_outro": "outro",
}

def expected_total():
    return round(sum(d for _, d, _ in CLIPS) - sum(f for _, _, f in CLIPS), 4)

if __name__ == "__main__":
    print("clips:", len(CLIPS), "expected total:", expected_total())
