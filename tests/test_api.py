"""后端接口的端到端测试（用 FastAPI 的 TestClient，不依赖网络与浏览器）。"""
import io

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app import app

client = TestClient(app)


def du(arr: np.ndarray) -> str:
    if arr.ndim == 2:
        im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8), "L")
    else:
        im = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    import base64

    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def blob(size=256):
    img = np.zeros((size, size), np.uint8)
    cv2.circle(img, (size // 2 - 60, size // 2), 50, 255, -1)
    cv2.circle(img, (size // 2 + 60, size // 2), 50, 255, -1)
    return (img > 0).astype(np.float32)


def test_index_and_status():
    assert client.get("/").status_code == 200
    r = client.get("/api/status")
    assert r.status_code == 200
    data = r.json()
    assert "saliency" in data and "text2img" in data
    assert [p["key"] for p in data["rosette_presets"]] == ["classic", "lotus", "sun", "coin"]
    assert len(data["motif_types"]) >= 10
    assert any(f["key"] == "mashanzheng" for f in data["fonts"])


def test_rosette_and_snowflake():
    r = client.post("/api/rosette", json={"size": 256, "preset": "classic"})
    assert r.status_code == 200
    data = r.json()
    assert data["folds"] == 8 and data["info"]["pieces_after"] == 1
    assert data["mask"].startswith("data:image/png")
    r = client.post("/api/snowflake", json={"size": 256, "seed": 1})
    assert r.status_code == 200 and r.json()["info"]["pieces"] == 1


def test_textcut():
    r = client.post("/api/textcut", json={"text": "囍", "size": 256, "style": "positive"})
    assert r.status_code == 200
    assert r.json()["info"]["pieces"] == 1


def test_analyze_connect_symmetry_morph():
    m = du(blob())
    a = client.post("/api/analyze", json={"mask": m}).json()
    assert a["stats"]["pieces"] == 2 and "overlay" in a
    c = client.post("/api/connect", json={"mask": m, "params": {"width": 6}}).json()
    assert c["report"]["pieces_after"] == 1 and len(c["report"]["bridges"]) == 1
    s = client.post("/api/symmetry", json={"mask": m, "kind": "mirror_x"}).json()
    # 左半边只有一个圆，镜像后是两个圆
    assert s["stats"]["pieces"] == 2 and len(s["fold_lines"]) == 1
    mo = client.post("/api/morph", json={"mask": m, "op": "smooth", "radius": 3}).json()
    assert mo["stats"]["pieces"] == 2
    assert client.post("/api/morph", json={"mask": m, "op": "explode"}).status_code == 400


def test_hollow():
    m = du(blob())
    r = client.post("/api/hollow", json={"mask": m, "params": {"type": "dot", "spacing": 14, "size": 8}})
    assert r.status_code == 200
    assert r.json()["info"]["count"] > 5
    region = np.zeros((256, 256), np.float32)
    region[100:156, 100:156] = 1
    r = client.post("/api/hollow", json={"mask": m, "params": {"type": "dot", "spacing": 10, "size": 6}, "region": du(region)})
    assert r.status_code == 200


def test_stylize_modes():
    m = blob()
    yy, xx = np.mgrid[0:256, 0:256]
    rgb = np.full((256, 256, 3), 240, np.uint8)
    rgb[m > 0.5] = np.stack([(xx * 255 // 256), (yy * 255 // 256), np.full((256, 256), 90)], -1)[m > 0.5]
    for mode in ("positive", "negative", "carve", "halftone", "lineart", "layers"):
        r = client.post("/api/stylize", json={"image": du(rgb), "mask": du(m), "params": {"mode": mode, "smooth": 2}})
        assert r.status_code == 200, mode
        data = r.json()
        assert data["mask"].startswith("data:image/png")
        if mode == "layers":
            assert len(data["layers"]) >= 2
    bad = client.post("/api/stylize", json={"image": du(rgb), "mask": du(np.zeros((64, 64), np.float32)), "params": {}})
    assert bad.status_code == 400


def test_vectorize_and_export():
    m = blob()
    v = client.post("/api/vectorize", json={"mask": du(m)}).json()
    assert v["path"].startswith("M") and v["contours"] == 2 and v["holes"] == 0
    r = client.post("/api/export/svg", json={
        "layers": [{"mask": du(m), "color": "#C8102E", "name": "主层"}],
        "size_mm": 100, "fold_kind": "mirror_x", "fold_folds": 8,
    })
    assert r.status_code == 200
    data = r.json()
    assert data["svg"].startswith("<?xml") and "<path" in data["svg"] and "fold-lines" in data["svg"]
    assert data["stats"][0]["cut_length_mm"] > 0
    assert client.post("/api/export/svg", json={"layers": []}).status_code == 400


def test_prepare_requires_model():
    rgb = np.full((64, 64, 3), 200, np.uint8)
    r = client.post("/api/prepare", json={"image": du(rgb), "size": 256, "segment": False})
    assert r.status_code == 200 and r.json()["size"] == 256


def test_bad_payload():
    r = client.post("/api/analyze", json={"mask": "not-a-data-url"})
    assert r.status_code == 500
