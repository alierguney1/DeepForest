import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parent.parent / "src" / "deepforest" / "nace_qa.py"
spec = importlib.util.spec_from_file_location("deepforest_nace_qa", MODULE_PATH)
nq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nq)

IMG = MODULE_PATH.parent / "data" / "2019_BLAN_3_751000_4330000_image_crop.jpg"
BODY = {
    "model": "drex-max-v2.5",
    "answers": {
        "agac_tepesi_var_mi": {"type": "noul", "noul": 0.94},
        "kutu_isabetli_mi": {"type": "noul", "noul": 0.88},
        "karar": {"type": "choice", "choice": "dogru", "confidence": 0.9},
    },
    "usage": {"input_tokens": 1200, "output_tokens": 0},
    "request_id": "req_df",
}


def test_normalize_box():
    assert nq.normalize_box([1, 2, 3, 4]) == [1.0, 2.0, 3.0, 4.0]
    assert nq.normalize_box({"xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}) == [1.0, 2.0, 3.0, 4.0]
    assert nq.normalize_box([5, 2, 3, 4]) is None
    assert nq.normalize_box("yok") is None


def test_prepare_crop_ve_payload():
    assert IMG.exists()
    prep = nq.prepare_crop(IMG, [20, 20, 120, 120])
    assert prep["data_url"].startswith("data:image/jpeg;base64,")
    assert prep["box"] == [20.0, 20.0, 120.0, 120.0]
    assert prep["box_in_crop"] and len(prep["box_in_crop"]) == 4
    assert max(prep["crop_size"]) <= nq.MAX_SIDE
    payload = nq.build_payload(prep, image_name=str(IMG))
    assert payload["images"] == [prep["data_url"]]
    assert "kutu_isabetli_mi" in payload["questions"]
    prep_no = nq.prepare_crop(IMG, None)
    assert "kutu_isabetli_mi" not in nq.build_payload(prep_no, image_name="x.jpg")["questions"]


def test_triage_crop_anahtarsiz_ve_mock():
    assert nq.triage_crop(IMG, [20, 20, 120, 120], api_key="")["error"] == "nace_not_configured"
    prep = nq.prepare_crop(IMG, [20, 20, 120, 120])
    seen = {}
    res = nq.triage_crop(
        IMG,
        [20, 20, 120, 120],
        api_key="k",
        prepared=prep,
        transport=lambda u, h, p, t: seen.update(a=h["Authorization"]) or BODY,
    )
    assert seen["a"] == "Bearer k"
    assert res["ok"] and res["karar"] == "dogru" and res["agac_tepesi_var_mi"] == 0.94
    assert nq.triage_crop(IMG, prepared=prep, api_key="k", transport=lambda *a: {"answers": {}})["error"] == "invalid_response"


def test_parse_result_boxsuz():
    body = {**BODY, "answers": {"agac_tepesi_var_mi": {"noul": 0.9}, "karar": {"choice": "belirsiz"}}}
    res = nq.parse_result(body, has_box=False)
    assert res["ok"] and res["kutu_isabetli_mi"] is None and res["karar"] == "belirsiz"
