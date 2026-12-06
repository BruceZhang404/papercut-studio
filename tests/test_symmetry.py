"""折叠对称与团花 / 雪花生成的测试。"""
import numpy as np
import pytest

from papercut import connectivity, rosette, symmetry, textcut


def blob(size=256):
    """左上方（对折 / 四折的基本域内）的一小团。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    m = np.zeros((size, size), np.float32)
    m[(xx - 40) ** 2 + (yy - 60) ** 2 < 18**2] = 1   # 左上角一个圆
    m[(xx - 70) ** 2 + (yy - 30) ** 2 < 8**2] = 1    # 上方一个小圆
    return m


def wedge_blob(size=256):
    """正上方 0~60° 扇区内的一小团（旋转对称的基本域）。"""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    m = np.zeros((size, size), np.float32)
    m[(xx - 160) ** 2 + (yy - 70) ** 2 < 18**2] = 1
    m[(xx - 150) ** 2 + (yy - 100) ** 2 < 7**2] = 1
    return m


def same_shape(a, b, tol=0.004):
    """旋转用线性插值，边缘会有少量过渡像素；按二值化后的不一致比例比较。"""
    a, b = a > 0.5, b > 0.5
    return (a != b).mean() < tol


def test_mirror_x_union_is_symmetric():
    out = symmetry.apply(blob(), "mirror_x")
    assert (out == out[:, ::-1]).all()
    assert out[:, :128].sum() == pytest.approx(blob()[:, :128].sum(), abs=1)


def test_quad_and_intersect():
    m = blob()
    u = symmetry.apply(m, "quad")
    assert (u == u[::-1, :]).all() and (u == u[:, ::-1]).all()
    i = symmetry.apply(m, "quad", mode="intersect")
    assert i.sum() <= u.sum()
    assert i.sum() == 0 or (i == i[::-1, ::-1]).all()


def test_radial_symmetry():
    m = wedge_blob()
    out = symmetry.apply(m, "radial", 6)
    for k in range(1, 6):
        assert same_shape(out, symmetry.rotate(out, 60 * k))
    assert out.sum() == pytest.approx(m[:128].sum() * 6, rel=0.08)


def test_dihedral_symmetry():
    out = symmetry.apply(wedge_blob(), "dihedral", 8)
    assert same_shape(out, out[:, ::-1])
    assert same_shape(out, symmetry.rotate(out, 45))


def test_none_and_invalid():
    m = blob()
    assert (symmetry.apply(m, "none") == (m > 0.5)).all()
    with pytest.raises(ValueError):
        symmetry.apply(m, "spiral")


def test_replicate_and_fold_lines():
    m = wedge_blob()
    out = symmetry.replicate(m, 6)
    assert same_shape(out, symmetry.rotate(out, 60))
    assert len(symmetry.fold_lines((256, 256), "mirror_x")) == 1
    assert len(symmetry.fold_lines((256, 256), "quad")) == 2
    assert len(symmetry.fold_lines((256, 256), "radial", 6)) == 6
    assert len(symmetry.fold_lines((256, 256), "dihedral", 8)) == 16


@pytest.mark.parametrize("preset", ["classic", "lotus", "sun", "coin"])
def test_rosette_presets_are_connected_and_symmetric(preset):
    res = rosette.make_rosette(size=512, preset=preset, text_mask_fn=textcut.text_mask_fn())
    m = res["mask"]
    assert connectivity.count_pieces(m) == 1
    assert m.mean() > 0.15
    # 旋转对称：任意整数倍旋转后（插值会带来少量边缘差异）形状一致
    for k in range(1, res["folds"]):
        assert same_shape(m, symmetry.rotate(m, 360.0 / res["folds"] * k), tol=0.02)
    # 没有错位纹样的团花还应关于竖直中线镜像对称
    if not any(r.get("phase") for r in res["rings"]):
        assert same_shape(m, m[:, ::-1], tol=0.002)


def test_random_rosette_is_reproducible_and_connected():
    a = rosette.make_rosette(size=400, preset="random", folds=6, seed=11)["mask"]
    b = rosette.make_rosette(size=400, preset="random", folds=6, seed=11)["mask"]
    c = rosette.make_rosette(size=400, preset="random", folds=6, seed=12)["mask"]
    assert (a == b).all()
    assert not (a == c).all()
    assert connectivity.count_pieces(a) == 1


def test_snowflake():
    res = rosette.snowflake(size=400, seed=3, arms=6, levels=2)
    m = res["mask"]
    assert connectivity.count_pieces(m) == 1
    assert same_shape(m, symmetry.rotate(m, 60), tol=0.03)
    assert m[200, 200] > 0.5


def test_ring_cut_types():
    rho, r, th, R, Rs = rosette.polar((200, 200))
    for kind in rosette.RING_TYPES:
        spec = {"type": kind, "r0": 0.5, "r1": 0.8, "r": 0.6, "rad": 0.05, "width": 0.05, "per": 2}
        cut = rosette.ring_cut(rho, r, th, Rs, spec, 6)
        assert cut.shape == (200, 200)
        assert cut.any()
        assert (cut == cut[:, ::-1]).all(), f"{kind} 应关于竖直中线对称"
