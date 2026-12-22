from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from train_model import (
    BEST_MODEL_PATH,
    BUILDING_TYPES,
    DATASET_PATH,
    DISTRICTS,
    FEATURE_COLUMNS,
    FEATURE_LABELS_AZ,
    METADATA_PATH,
    MODEL_LABELS_AZ,
    MODELS_PATH,
    RENOVATION_LEVELS,
    train_and_save,
)

BASE_DIR = Path(__file__).resolve().parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)
CORS(app)

_state_lock = threading.Lock()
_models: dict[str, Any] = {}
_metadata: dict[str, Any] = {}
_dataset_df: pd.DataFrame | None = None


def ensure_loaded() -> None:
    """Model faylları yoxdursa avtomatik öyrədir, varsa yaddaşa yükləyir."""
    global _models, _metadata, _dataset_df
    with _state_lock:
        if not (MODELS_PATH.exists() and METADATA_PATH.exists() and DATASET_PATH.exists()):
            _metadata = train_and_save()
            _models = joblib.load(MODELS_PATH)
            _dataset_df = pd.read_csv(DATASET_PATH)
            return

        if not _models:
            _models = joblib.load(MODELS_PATH)
        if not _metadata:
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                _metadata = json.load(f)
        if _dataset_df is None:
            _dataset_df = pd.read_csv(DATASET_PATH)


def validate_apartment_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []

    district = str(payload.get("district", "Yasamal")).strip()
    if district not in DISTRICTS:
        errors.append("Seçilmiş rayon düzgün deyil.")

    building_type = str(payload.get("building_type", "Yeni tikili")).strip()
    if building_type not in BUILDING_TYPES:
        errors.append("Tikili növü düzgün deyil.")

    renovation = str(payload.get("renovation", "Orta təmir")).strip()
    if renovation not in RENOVATION_LEVELS:
        errors.append("Təmir səviyyəsi düzgün deyil.")

    def parse_num(field: str, min_v: float, max_v: float, as_int: bool = False) -> float | int:
        raw = payload.get(field)
        try:
            val = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{FEATURE_LABELS_AZ.get(field, field)} rəqəm olmalıdır.")
            return min_v
        if val < min_v or val > max_v:
            errors.append(
                f"{FEATURE_LABELS_AZ.get(field, field)} {min_v} ilə {max_v} arasında olmalıdır."
            )
            val = max(min_v, min(max_v, val))
        return int(round(val)) if as_int else round(val, 1)

    area_sqm = parse_num("area_sqm", 20, 400, as_int=False)
    rooms = parse_num("rooms", 1, 8, as_int=True)
    total_floors = parse_num("total_floors", 1, 35, as_int=True)
    floor = parse_num("floor", 1, 35, as_int=True)
    metro_distance_min = parse_num("metro_distance_min", 1, 60, as_int=True)

    if floor > total_floors:
        errors.append("Mərtəbə binanın ümumi mərtəbə sayından böyük ola bilməz.")

    def parse_flag(field: str) -> int:
        raw = payload.get(field, 0)
        if isinstance(raw, bool):
            return 1 if raw else 0
        try:
            return 1 if int(raw) == 1 else 0
        except (TypeError, ValueError):
            return 0

    cleaned = {
        "district": district,
        "area_sqm": float(area_sqm),
        "rooms": int(rooms),
        "floor": int(floor),
        "total_floors": int(total_floors),
        "building_type": building_type,
        "renovation": renovation,
        "metro_distance_min": int(metro_distance_min),
        "has_deed": parse_flag("has_deed"),
        "has_elevator": parse_flag("has_elevator"),
        "has_parking": parse_flag("has_parking"),
    }
    return cleaned, errors


def compute_feature_impacts(
    best_model: Any,
    cleaned: dict[str, Any],
    baseline_input: dict[str, Any],
    final_price: float,
) -> list[dict[str, Any]]:
    """Hər bir parametrin baza mənzilə nisbətən qiymətə fərdi təsirini hesablayır."""
    rows = []
    changed_cols = []

    for col in FEATURE_COLUMNS:
        if cleaned[col] == baseline_input[col]:
            continue
        row = dict(baseline_input)
        row[col] = cleaned[col]
        if col == "total_floors" and row["floor"] > row["total_floors"]:
            row["floor"] = row["total_floors"]
        if col == "floor" and row["floor"] > row["total_floors"]:
            row["total_floors"] = row["floor"]
        rows.append(row)
        changed_cols.append(col)

    baseline_price = float(best_model.predict(pd.DataFrame([baseline_input]))[0])
    if not rows:
        return []

    preds = best_model.predict(pd.DataFrame(rows))
    impacts = []
    for col, pred in zip(changed_cols, preds):
        delta = float(pred) - baseline_price
        if abs(delta) < 250:
            continue
        raw_val = cleaned[col]
        if col in ("has_deed", "has_elevator", "has_parking"):
            display_val = "Var" if raw_val == 1 else "Yoxdur"
        elif col == "area_sqm":
            display_val = f"{raw_val:g} m²"
        elif col == "metro_distance_min":
            display_val = f"{raw_val} dəq"
        else:
            display_val = str(raw_val)

        impacts.append({
            "feature": col,
            "label": FEATURE_LABELS_AZ[col],
            "value": display_val,
            "delta_azn": round(delta, 0),
            "delta_pct": round((delta / baseline_price) * 100.0, 1),
        })

    impacts.sort(key=lambda x: abs(x["delta_azn"]), reverse=True)
    return impacts[:7]


@app.route("/")
def index() -> str:
    ensure_loaded()
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():
    ensure_loaded()
    return jsonify({
        "status": "ok",
        "best_model": _metadata["best_model"]["name"],
        "models_loaded": len(_models),
        "best_model_file": BEST_MODEL_PATH.exists(),
    })


@app.route("/api/meta", methods=["GET"])
def get_meta():
    ensure_loaded()
    return jsonify(_metadata)


@app.route("/api/predict", methods=["POST"])
def predict():
    ensure_loaded()
    payload = request.get_json(silent=True) or {}
    cleaned, errors = validate_apartment_payload(payload)
    if errors:
        return jsonify({"error": errors[0], "errors": errors}), 400

    input_df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    best_key = _metadata["best_model"]["key"]
    best_mae = float(_metadata["best_model"]["mae"])

    model_predictions = []
    all_values = []
    for entry in _metadata["models"]:
        key = entry["key"]
        pred = float(_models[key].predict(input_df)[0])
        pred = max(25000.0, round(pred / 100.0) * 100.0)
        all_values.append(pred)
        model_predictions.append({
            "key": key,
            "name": MODEL_LABELS_AZ[key],
            "price_azn": round(pred, 0),
            "price_per_sqm": round(pred / cleaned["area_sqm"], 0),
            "r2": entry["r2"],
            "is_best": key == best_key,
        })

    best_price = next(m["price_azn"] for m in model_predictions if m["is_best"])
    spread = float(np.std(all_values))
    margin = max(best_mae * 0.75, spread * 1.1)
    low_price = max(25000.0, round((best_price - margin) / 500.0) * 500.0)
    high_price = round((best_price + margin) / 500.0) * 500.0

    # Seçilmiş rayon üzrə orta bazar müqayisəsi
    district_info = next(
        (d for d in _metadata["district_stats"] if d["district"] == cleaned["district"]),
        None,
    )
    predicted_ppm = round(best_price / cleaned["area_sqm"], 0)
    district_diff_pct = None
    if district_info and district_info["avg_ppm"]:
        district_diff_pct = round(
            ((predicted_ppm - district_info["avg_ppm"]) / district_info["avg_ppm"]) * 100.0, 1
        )

    impacts = compute_feature_impacts(
        _models[best_key],
        cleaned,
        _metadata["baseline_input"],
        best_price,
    )

    return jsonify({
        "input": cleaned,
        "best_model": _metadata["best_model"]["name"],
        "best_model_key": best_key,
        "predicted_price": round(best_price, 0),
        "price_per_sqm": predicted_ppm,
        "range_low": low_price,
        "range_high": high_price,
        "baseline_price": _metadata["baseline_price"],
        "district_avg_ppm": district_info["avg_ppm"] if district_info else None,
        "district_diff_pct": district_diff_pct,
        "model_predictions": model_predictions,
        "feature_impacts": impacts,
    })


@app.route("/api/dataset", methods=["GET"])
def get_dataset():
    ensure_loaded()
    assert _dataset_df is not None

    district = request.args.get("district", "").strip()
    building_type = request.args.get("building_type", "").strip()
    try:
        limit = max(5, min(100, int(request.args.get("limit", 25))))
    except ValueError:
        limit = 25

    filtered = _dataset_df
    if district and district != "all":
        filtered = filtered[filtered["district"] == district]
    if building_type and building_type != "all":
        filtered = filtered[filtered["building_type"] == building_type]

    subset = filtered.head(limit).copy()
    subset["price_per_sqm"] = (subset["price_azn"] / subset["area_sqm"]).round(0)

    return jsonify({
        "total_matching": int(len(filtered)),
        "total_rows": int(len(_dataset_df)),
        "rows": subset.to_dict(orient="records"),
    })


@app.route("/api/retrain", methods=["POST"])
def retrain():
    global _models, _metadata, _dataset_df
    payload = request.get_json(silent=True) or {}
    try:
        seed = int(payload.get("seed", np.random.randint(1, 9999)))
    except (TypeError, ValueError):
        seed = 42
    try:
        n_samples = max(800, min(4000, int(payload.get("n_samples", 2000))))
    except (TypeError, ValueError):
        n_samples = 2000

    with _state_lock:
        _metadata = train_and_save(n_samples=n_samples, seed=seed)
        _models = joblib.load(MODELS_PATH)
        _dataset_df = pd.read_csv(DATASET_PATH)

    return jsonify({
        "status": "retrained",
        "metadata": _metadata,
    })


if __name__ == "__main__":
    ensure_loaded()
    print("Server işə salınır: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
