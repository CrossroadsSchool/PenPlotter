import pytest
from fastapi.testclient import TestClient

skimage_data = pytest.importorskip("skimage.data")
from portrait_plotter import server  # noqa: E402
from portrait_plotter.pipeline import Pipeline  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    server.SETTINGS_FILE = tmp_path_factory.mktemp("d") / "settings.json"
    server.DATA_DIR = server.SETTINGS_FILE.parent
    return TestClient(server.app)


def test_pipeline_caches_earlier_stages():
    p = Pipeline()
    p.set_photo(skimage_data.astronaut(), is_bgr=False)
    assert p.faces, "face should be detected in the sample portrait"
    r1 = p.run({"style": {"name": "hatching"}})
    assert "subject" in r1.timings
    r2 = p.run({"style": {"name": "hatching", "params": {"spacing_mm": 2.0}}})
    assert "subject" not in r2.timings and "tone" not in r2.timings   # reused
    assert "style" in r2.timings
    assert r2.stats["draw_mm"] < r1.stats["draw_mm"]                  # wider spacing = less ink
    assert 0.2 < r2.subject.mask.mean() < 0.95                        # background actually removed


def test_api_flow(client):
    assert client.post("/api/process", json={}).status_code == 409    # no photo yet
    assert client.post("/api/sample").json()["faces"] >= 1
    r = client.post("/api/process", json={"style": {"name": "tsp_art", "params": {"budget_s": 1}},
                                          "machine": {"pen_control": "servo", "pen_up_cmd": "M3 S1",
                                                      "pen_down_cmd": "M3 S2"}})
    assert r.status_code == 200 and r.json()["stats"]["strokes"] >= 1
    g = client.get("/api/gcode")
    assert g.status_code == 200 and "M3 S2" in g.text
    assert client.get("/api/preview.svg").text.startswith("<svg")
    for stage in ("source", "subject", "tone"):
        assert client.get(f"/api/image/{stage}.jpg").headers["content-type"] == "image/jpeg"
    assert client.post("/api/process", json={"style": {"name": "nope"}}).status_code == 400
    d = client.get("/api/defaults").json()
    assert {s["name"] for s in d["styles"]} >= {"edge_sketch", "hatching", "contours", "tsp_art"}


def test_bad_upload_rejected(client):
    r = client.post("/api/photo", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400
