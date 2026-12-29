import io
import numpy as np
import pytest

import app as df_app


@pytest.fixture
def client():
    df_app.app.config["TESTING"] = True
    with df_app.app.test_client() as c:
        yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    assert data["weightsTotal"] == 7


def test_detect_missing_and_unsupported(client):
    assert client.post("/detect", data={}).status_code == 400
    bad = (io.BytesIO(b"hello"), "notes.txt")
    assert client.post("/detect", data={"file": bad}, content_type="multipart/form-data").status_code == 400


def test_detect_corrupt_image_returns_400(client):
    bad_img = (io.BytesIO(b"not-a-valid-png"), "fake.png")
    resp = client.post("/detect", data={"file": bad_img}, content_type="multipart/form-data")
    assert resp.status_code == 400


def test_extract_scores_parses_structured_report():
    sample = """
Key Indicators
- Image Quality: 0.85
- Facial Inconsistencies: 0.22
- Background Anomalies: 0.10
- Lighting Irregularities: 0.18
"""
    scores = df_app.extract_scores(sample)
    assert scores["Image Quality"] == pytest.approx(0.85)
    assert scores["Facial Inconsistencies"] == pytest.approx(0.22)


def test_generate_report_without_gemini_returns_no_fake_scores():
    old = df_app.genai
    df_app.genai = None
    try:
        text, scores = df_app.generate_report(True, 0.82, is_video=False)
        assert "GEMINI_API_KEY not configured" in text
        assert scores == {}
    finally:
        df_app.genai = old


def test_heatmaps_and_empty_radar_no_zerodiv():
    flat = np.full((64, 64, 3), 120, dtype=np.uint8)
    hm1 = df_app.generate_face_heatmap(flat, (10, 10, 20, 20))
    hm2 = df_app.generate_attention_heatmap(flat)
    assert hm1.shape == flat.shape
    assert hm2.shape == flat.shape
    assert df_app.create_radar_chart({}) is None
    assert df_app.create_bar_chart({}) is None
