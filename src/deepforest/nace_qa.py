"""Optional Nace Drex vision QA for tree-crown boxes (active-learning pre-triage).

Given an image and an optional bounding box, crop the region, send a small JPEG to Nace
Drex Max v2.5 and ask: ``agac_tepesi_var_mi`` (is a tree crown visible?), ``kutu_isabetli_mi``
(does the box tightly enclose a single crown?) and ``karar`` (dogru / kutu_kaymali /
yanlis_pozitif / belirsiz). This is a review helper only; it never changes labels or trains
anything by itself.

Set ``NACE_API_KEY`` in the environment to use it; the key is never logged or stored. No
network call happens without a key. Pillow is required only for cropping/encoding.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

NACE_URL = "https://console.nace.ai/v1/systemone"
DEFAULT_MODEL = "drex-max-v2.5"
RETRY_STATUS = {429, 500, 503, 529}
MAX_SIDE = 540
BOX_PAD = 0.25  # 25% context around the box so the reviewer can judge the boundary

Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]

QUESTIONS: dict[str, Any] = {
    "agac_tepesi_var_mi": {
        "type": "noul",
        "instructions": (
            "Does the image show a visible tree crown / the target individual tree top in the highlighted region?"
        ),
        "criteria": {
            "true": "A tree crown (or the target individual) is clearly visible in the crop.",
            "false": "No tree crown is visible: bare ground, shadow, another object or empty tile.",
        },
    },
    "kutu_isabetli_mi": {
        "type": "noul",
        "instructions": (
            "Does the bounding box (visible in the crop) tightly and accurately enclose exactly one tree crown, "
            "with the crown centred and not clipped by the box edges?"
        ),
        "criteria": {
            "true": "The box tightly encloses a single crown with the centre inside and no major clipping.",
            "false": "The box is shifted, too large/small, covers multiple crowns, or misses the crown.",
        },
    },
    "karar": {
        "type": "choice",
        "instructions": "What is the best QA verdict for this boxed tree-crown crop? Pick one.",
        "criteria": {
            "dogru": "A visible single tree crown is tightly and correctly boxed.",
            "kutu_kaymali": "There is a tree crown but the box is shifted, too small or too large.",
            "yanlis_pozitif": "No tree crown in the box / false positive.",
            "belirsiz": "The crop is too unclear, dark, blurry or ambiguous to decide.",
        },
    },
}


def _p(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def normalize_box(box: Any) -> list[float] | None:
    """Accepts ``[xmin, ymin, xmax, ymax]`` or ``{"xmin": ..., "ymin": ..., "xmax": ..., "ymax": ...}``."""
    if box is None:
        return None
    if isinstance(box, dict):
        try:
            vals = [float(box[k]) for k in ("xmin", "ymin", "xmax", "ymax")]
        except (KeyError, TypeError, ValueError):
            return None
    elif isinstance(box, (list, tuple)) and len(box) == 4:
        try:
            vals = [float(v) for v in box]
        except (TypeError, ValueError):
            return None
    else:
        return None
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        return None
    return vals


def _open_image(path: str | Path):
    from PIL import Image  # lazy: only needed when cropping/encoding

    img = Image.open(path)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")
    return img


def prepare_crop(image_path: str | Path, box: Any = None, pad: float = BOX_PAD, max_side: int = MAX_SIDE) -> dict[str, Any]:
    """Returns ``{"data_url": ..., "box": [x0,y0,x1,y1], "image_size": [w,h], "crop_size": [w,h]}``."""
    from PIL import ImageDraw

    img = _open_image(image_path)
    W, H = img.size
    norm = normalize_box(box)
    if norm is not None:
        x0, y0, x1, y1 = norm
        bw, bh = x1 - x0, y1 - y0
        px, py = bw * pad, bh * pad
        cx0, cy0 = max(0, int(x0 - px)), max(0, int(y0 - py))
        cx1, cy1 = min(W, int(x1 + px)), min(H, int(y1 + py))
        crop = img.crop((cx0, cy0, cx1, cy1))
        draw = ImageDraw.Draw(crop)
        # Draw the box outline on the crop so the reviewer sees the proposed boundary.
        bx0, by0, bx1, by1 = x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0
        lw = max(2, int(min(crop.size) * 0.01))
        draw.rectangle([bx0, by0, bx1, by1], outline=(255, 0, 0), width=lw)
        box_in_crop = [round(bx0, 1), round(by0, 1), round(bx1, 1), round(by1, 1)]
    else:
        cx0, cy0 = 0, 0
        crop = img
        box_in_crop = None
    cw, ch = crop.size
    scale = min(1.0, max_side / max(cw, ch)) if max(cw, ch) > 0 else 1.0
    if scale < 1.0:
        crop = crop.resize((max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))), resample=3)
    buf = io.BytesIO()
    crop.convert("RGB").save(buf, format="JPEG", quality=82)
    data_url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "data_url": data_url,
        "box": norm,
        "box_in_crop": box_in_crop,
        "image_size": [W, H],
        "crop_size": list(crop.size),
    }


def build_payload(prepared: dict[str, Any], *, image_name: str | None = None, model: str = DEFAULT_MODEL) -> dict[str, Any]:
    state: dict[str, Any] = {
        "image": Path(image_name).name if image_name else None,
        "image_size": prepared.get("image_size"),
        "crop_size": prepared.get("crop_size"),
        "box": prepared.get("box"),
        "box_in_crop": prepared.get("box_in_crop"),
        "box_drawn_in_red": prepared.get("box") is not None,
    }
    questions = dict(QUESTIONS)
    if prepared.get("box") is None:
        questions.pop("kutu_isabetli_mi", None)
    return {
        "model": model,
        "state": {k: v for k, v in state.items() if v is not None},
        "questions": questions,
        "images": [prepared["data_url"]],
    }


def _default_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    last: Exception | None = None
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in RETRY_STATUS and attempt == 1:
                time.sleep(0.5)
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
            if attempt == 1:
                time.sleep(0.5)
                continue
            raise
    raise RuntimeError(f"Nace request failed: {last}")


def parse_result(body: Any, *, has_box: bool = True, model: str = DEFAULT_MODEL) -> dict[str, Any] | None:
    answers = body.get("answers") if isinstance(body, dict) else None
    if not isinstance(answers, dict):
        return None
    agac = answers.get("agac_tepesi_var_mi")
    p_agac = _p(agac.get("noul")) if isinstance(agac, dict) else None
    if p_agac is None:
        return None
    kutu_p = None
    if has_box:
        kutu = answers.get("kutu_isabetli_mi")
        kutu_p = _p(kutu.get("noul")) if isinstance(kutu, dict) else None
        if kutu_p is None:
            return None
    karar = answers.get("karar")
    if not isinstance(karar, dict) or karar.get("choice") not in ("dogru", "kutu_kaymali", "yanlis_pozitif", "belirsiz"):
        return None
    return {
        "ok": True,
        "model": body.get("model") or model,
        "agac_tepesi_var_mi": p_agac,
        "kutu_isabetli_mi": kutu_p,
        "karar": karar["choice"],
        "karar_guveni": _p(karar.get("confidence")),
        "usage": body.get("usage") or {},
        "request_id": body.get("request_id"),
    }


def triage_crop(
    image_path: str | Path,
    box: Any = None,
    *,
    api_key: str | None = None,
    model: str | None = None,
    transport: Transport | None = None,
    timeout: float = 30.0,
    api_url: str | None = None,
    prepared: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Crop, ask Nace and return a verdict; never raises and never returns the API key."""
    key = str(api_key if api_key is not None else os.environ.get("NACE_API_KEY", "")).strip()
    if not key:
        return {"ok": False, "error": "nace_not_configured"}
    try:
        prep = prepared if prepared is not None else prepare_crop(image_path, box)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"crop_error: {type(exc).__name__}: {exc}"}
    used_model = model or os.environ.get("NACE_MODEL") or DEFAULT_MODEL
    payload = build_payload(prep, image_name=str(image_path), model=used_model)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    started = time.perf_counter()
    try:
        body = (transport or _default_transport)(
            api_url or os.environ.get("NACE_API_URL") or NACE_URL, headers, payload, timeout
        )
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return {"ok": False, "error": "nace_unavailable"}
    res = parse_result(body, has_box=prep.get("box") is not None, model=used_model)
    if res is None:
        return {"ok": False, "error": "invalid_response"}
    res["latency_ms"] = round((time.perf_counter() - started) * 1000)
    return res


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Nace Drex tree-crown box QA")
    ap.add_argument("image")
    ap.add_argument("--box", help="xmin,ymin,xmax,ymax (piksel)")
    ap.add_argument("--model", default=os.environ.get("NACE_MODEL") or DEFAULT_MODEL)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    box = [float(x) for x in args.box.split(",")] if args.box else None
    prep = prepare_crop(args.image, box)
    if args.dry_run:
        payload = build_payload(prep, image_name=args.image, model=args.model)
        print(f"kırpma {prep['crop_size']} | görsel {len(prep['data_url'])} kar | sorular {sorted(payload['questions'])}")
        return 0
    res = triage_crop(args.image, box, model=args.model, prepared=prep)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
