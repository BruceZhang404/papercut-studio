"""距离场、形态学与骨架的测试。"""
import numpy as np
import cv2
import pytest

from papercut import sdf


def test_signed_distance_sign_and_scale():
    m = np.zeros((101, 101), np.float32)
    m[40:60, 40:60] = 1
    sd = sdf.signed_distance(m)
    assert sd[50, 50] == pytest.approx(10.0, abs=0.6)
    assert sd[50, 20] == pytest.approx(-20.0, abs=0.6)
    assert (sd[m > 0.5] > 0).all() and (sd[m < 0.5] < 0).all()


def test_smooth_shape_rounds_corners():
    m = np.zeros((200, 200), np.float32)
    m[50:150, 50:150] = 1
    out = sdf.smooth_shape(m, 6.0)
    # 四个角被磨圆：角上的像素不再是纸
    assert out[50, 50] < 0.5 and out[149, 149] < 0.5
    # 边中点与中心仍是纸，面积略小于原正方形
    assert out[50, 100] > 0.5 and out[100, 100] > 0.5
    assert 0.9 < out.sum() / m.sum() < 1.0


def test_smooth_shape_keeps_thin_with_keep_thin():
    m = np.zeros((200, 200), np.float32)
    m[90:110, 90:110] = 1
    m[98:102, 20:180] = 1
    gone = sdf.smooth_shape(m, 8.0)
    kept = sdf.smooth_shape(m, 8.0, keep_thin=2.0)
    assert gone[100, 40] < 0.5
    assert kept[100, 40] > 0.5


def test_morph_ops():
    m = np.zeros((100, 100), np.float32)
    cv2.circle(m, (50, 50), 25, 1.0, -1)
    assert sdf.morph(m, "dilate", 3).sum() > m.sum()
    assert sdf.morph(m, "erode", 3).sum() < m.sum()
    # 圆盘对开、闭运算基本不变
    assert sdf.morph(m, "open", 3).sum() == pytest.approx(m.sum(), rel=0.03)
    assert sdf.morph(m, "close", 3).sum() == pytest.approx(m.sum(), rel=0.03)
    # 正方形开运算会磨圆四角
    sq = np.zeros((100, 100), np.float32)
    sq[40:60, 40:60] = 1
    assert sdf.morph(sq, "open", 3)[40, 40] < 0.5


def test_clean_and_fill_holes():
    m = np.zeros((200, 200), np.float32)
    m[20:180, 20:180] = 1
    m[90:110, 90:110] = 0      # 大孔
    m[30:33, 30:33] = 0        # 小孔
    m[185:188, 185:188] = 1    # 纸屑
    out = sdf.clean(m, min_paper=20, min_hole=40)
    assert out[31, 31] > 0.5, "小孔应被填上"
    assert out[100, 100] < 0.5, "大孔应保留"
    assert out[186, 186] < 0.5, "纸屑应被去掉"
    assert sdf.fill_holes(m)[100, 100] > 0.5


def test_skeleton_is_one_pixel_wide():
    m = np.zeros((200, 200), np.float32)
    cv2.circle(m, (100, 100), 60, 1.0, -1)
    cv2.line(m, (100, 40), (100, 5), 1.0, 5)
    sk = sdf.skeleton(m)
    assert sk[100, 100]
    assert sk[5:35, 98:103].any(), "细触角应保留在骨架里"
    # 骨架像素的 3x3 邻域内不应出现 2x2 的实心块
    dense = sk[:-1, :-1] & sk[1:, :-1] & sk[:-1, 1:] & sk[1:, 1:]
    assert dense.sum() == 0


def test_skeleton_of_thick_shape_is_centered():
    m = np.zeros((400, 400), np.float32)
    m[100:300, 100:300] = 1
    sk = sdf.skeleton(m)
    ys, xs = np.nonzero(sk)
    assert abs(ys.mean() - 199.5) < 3 and abs(xs.mean() - 199.5) < 3


def test_frame_mask_shapes():
    for shape, ratio in [("circle", 0.665), ("square", 0.846), ("diamond", 0.738), ("full", 1.0)]:
        f = sdf.frame_mask((300, 300), shape)
        assert 0.3 < f.mean() <= 1.0
        assert f[150, 150] > 0.5
        assert abs(f.mean() - ratio) < 0.06
        assert (f == f[::-1, ::-1]).all(), "外形应当中心对称"
