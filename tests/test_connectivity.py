"""连通性分析与桥接修复的测试。"""
import numpy as np
import cv2
import pytest

from papercut import connectivity, sdf


def two_blobs(size=400, gap=40, r=50):
    """两块被 gap 隔开的圆。"""
    img = np.zeros((size, size), np.uint8)
    cv2.circle(img, (size // 2 - r - gap // 2, size // 2), r, 255, -1)
    cv2.circle(img, (size // 2 + r + gap // 2, size // 2), r, 255, -1)
    return (img > 0).astype(np.float32)


def test_label_and_counts():
    m = two_blobs()
    assert connectivity.count_pieces(m) == 2
    assert connectivity.count_holes(m) == 0
    ring = sdf.frame_mask((200, 200), "circle")
    ring[90:110, 90:110] = 0
    assert connectivity.count_pieces(ring) == 1
    assert connectivity.count_holes(ring) == 1


def test_bridge_connects_pieces():
    m = two_blobs()
    out, rep = connectivity.repair(m, width=6, max_len=200, min_island_area=0, fillet=False)
    assert rep["pieces_before"] == 2
    assert rep["pieces_after"] == 1
    assert len(rep["bridges"]) == 1
    # 最近点之间的桥长应接近 gap
    assert 0.8 * 40 <= rep["bridges"][0]["length"] <= 1.2 * 40
    assert (out >= m).all(), "桥只能补纸，不能削纸"


def test_bridge_respects_max_len():
    m = two_blobs(gap=120)
    out, rep = connectivity.repair(m, width=6, max_len=60, min_island_area=0)
    assert rep["pieces_after"] == 2
    assert rep["bridges"] == []


def test_bridges_form_minimum_spanning_tree():
    # 三个圆排成一条线：A—B 近，B—C 近，A—C 远。最小生成树应选 A-B、B-C，总长约 2*gap
    img = np.zeros((500, 500), np.uint8)
    for cx in (80, 190, 300):
        cv2.circle(img, (cx, 250), 40, 255, -1)
    m = (img > 0).astype(np.float32)
    bridges = connectivity.plan_bridges(m, max_len=300)
    assert len(bridges) == 2
    assert sum(b.length for b in bridges) < 2.2 * 30
    assert all(b.length < 60 for b in bridges), "不应出现跨越两个间隙的长桥"


def test_dust_removed_and_reported():
    m = two_blobs()
    m[10:14, 10:14] = 1
    out, rep = connectivity.repair(m, width=6, min_island_area=40, fillet=False)
    assert rep["removed_dust"] == 1
    assert rep["pieces_after"] == 1


def test_fillet_never_removes_paper():
    m = two_blobs()
    m[195:205, 200:300] = 0
    m[198:202, 150:350] = 1  # 一条 4 像素宽的细线穿过两块
    out, rep = connectivity.repair(m, width=8, min_island_area=0, fillet=True)
    assert rep["pieces_after"] == 1
    thin = m[198:202, 160:340] > 0.5
    assert (out[198:202, 160:340][thin] > 0.5).mean() > 0.95, "圆角处理不应抹掉细线"


def test_reinforce_thickens_neck():
    img = np.zeros((300, 300), np.uint8)
    cv2.circle(img, (90, 150), 60, 255, -1)
    cv2.circle(img, (210, 150), 60, 255, -1)
    cv2.rectangle(img, (140, 148), (160, 152), 255, -1)
    m = (img > 0).astype(np.float32)
    before = connectivity.analyze(m, weak_width=8)["min_thickness"]
    out, n = connectivity.reinforce(m, 8.0)
    after = connectivity.analyze(out, weak_width=8)["min_thickness"]
    assert n > 0
    assert after > before + 1.5
    assert connectivity.count_pieces(out) == 1


def test_weak_points_ignore_sharp_tips():
    # 一个尖角三角形：尖端很细，但那是尖角不是细颈
    img = np.zeros((300, 300), np.uint8)
    cv2.fillPoly(img, [np.array([[30, 150], [270, 60], [270, 240]])], 255)
    m = (img > 0).astype(np.float32)
    assert connectivity.weak_points(m, 4.0).sum() == 0


def test_overlay_marks_islands():
    m = two_blobs()
    ov = connectivity.overlay(m)
    assert ov.shape == (400, 400, 4)
    assert (ov[..., 3] > 0).sum() > 1000
    # 最大的一块不着色
    assert ov[200, 100, 3] == 0


def test_analyze_keys():
    stats = connectivity.analyze(two_blobs())
    assert set(stats) >= {"pieces", "holes", "weak_points", "min_thickness", "area_ratio"}
    assert stats["pieces"] == 2
    assert stats["largest_ratio"] == pytest.approx(0.5, abs=0.01)


def test_empty_mask():
    m = np.zeros((100, 100), np.float32)
    out, rep = connectivity.repair(m)
    assert rep["pieces_after"] == 0
    assert rep["bridges"] == []
    assert connectivity.analyze(m)["pieces"] == 0
