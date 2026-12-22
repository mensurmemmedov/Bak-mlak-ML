"""Bakı mənzil qiymətləri üçün sintetik dataset yaradır və 4 ML modelini öyrədir."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DATASET_PATH = DATA_DIR / "baku_apartments.csv"
MODELS_PATH = MODELS_DIR / "all_models.joblib"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"

DISTRICTS = {
    "Səbail": 3350,
    "Nəsimi": 2720,
    "Nərimanov": 2580,
    "Yasamal": 2360,
    "Xətai": 2240,
    "Nizami": 2080,
    "Binəqədi": 1820,
    "Xəzər": 1590,
    "Suraxanı": 1460,
    "Sabunçu": 1410,
    "Qaradağ": 1240,
}

BUILDING_TYPES = ["Yeni tikili", "Köhnə tikili"]
RENOVATION_LEVELS = ["Təmirsiz", "Orta təmir", "Əla təmir"]

FEATURE_LABELS_AZ = {
    "district": "Rayon",
    "area_sqm": "Sahə (m²)",
    "rooms": "Otaq sayı",
    "floor": "Mərtəbə",
    "total_floors": "Binanın mərtəbə sayı",
    "building_type": "Tikili növü",
    "renovation": "Təmir səviyyəsi",
    "metro_distance_min": "Metroya məsafə (dəq)",
    "has_deed": "Çıxarış (Kupça)",
    "has_elevator": "Lift",
    "has_parking": "Yeraltı parkinq",
}

CATEGORICAL_FEATURES = ["district", "building_type", "renovation"]
NUMERIC_FEATURES = [
    "area_sqm",
    "rooms",
    "floor",
    "total_floors",
    "metro_distance_min",
    "has_deed",
    "has_elevator",
    "has_parking",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

MODEL_LABELS_AZ = {
    "ridge": "Ridge Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost Regressor",
}


def generate_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Realistik Bakı bazar qanunauyğunluqlarına uyğun sintetik dataset yaradır."""
    rng = np.random.default_rng(seed)

    district_names = list(DISTRICTS.keys())
    district_probs = np.array([
        0.09, 0.12, 0.14, 0.15, 0.13, 0.10, 0.09, 0.05, 0.05, 0.05, 0.03
    ])
    district_probs = district_probs / district_probs.sum()

    districts = rng.choice(district_names, size=n_samples, p=district_probs)
    building_types = rng.choice(BUILDING_TYPES, size=n_samples, p=[0.66, 0.34])

    total_floors = np.where(
        building_types == "Yeni tikili",
        rng.integers(9, 22, size=n_samples),
        rng.choice([5, 9, 10, 12], size=n_samples, p=[0.42, 0.43, 0.08, 0.07]),
    )
    floors = np.array([
        int(rng.integers(1, tf + 1)) for tf in total_floors
    ])

    rooms = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.16, 0.35, 0.32, 0.13, 0.04])

    base_area_by_rooms = {1: 48, 2: 74, 3: 108, 4: 148, 5: 196}
    area_sqm = np.array([
        np.clip(
            base_area_by_rooms[r]
            + (12 if bt == "Yeni tikili" else -10)
            + rng.normal(0, 11 + r * 2.5),
            28,
            290,
        )
        for r, bt in zip(rooms, building_types)
    ])
    area_sqm = np.round(area_sqm, 1)

    renovation = rng.choice(RENOVATION_LEVELS, size=n_samples, p=[0.18, 0.37, 0.45])

    metro_base = {
        "Səbail": 7,
        "Nəsimi": 6,
        "Nərimanov": 6,
        "Yasamal": 8,
        "Xətai": 9,
        "Nizami": 10,
        "Binəqədi": 13,
        "Xəzər": 24,
        "Suraxanı": 22,
        "Sabunçu": 19,
        "Qaradağ": 29,
    }
    metro_distance_min = np.array([
        int(np.clip(rng.normal(metro_base[d], 4.5), 2, 45))
        for d in districts
    ])

    has_deed = np.where(
        building_types == "Köhnə tikili",
        rng.binomial(1, 0.94, size=n_samples),
        rng.binomial(1, 0.72, size=n_samples),
    )
    has_elevator = np.where(
        total_floors >= 6,
        rng.binomial(1, 0.96, size=n_samples),
        rng.binomial(1, 0.08, size=n_samples),
    )
    has_parking = np.where(
        building_types == "Yeni tikili",
        rng.binomial(1, 0.56, size=n_samples),
        rng.binomial(1, 0.09, size=n_samples),
    )

    # Hər kvadrat metr üçün bazar əsaslı qiymət düsturu + realistik səs-küy
    prices = []
    for i in range(n_samples):
        base_ppm = DISTRICTS[districts[i]]

        if building_types[i] == "Yeni tikili":
            base_ppm *= 1.13
        else:
            base_ppm *= 0.91

        if renovation[i] == "Təmirsiz":
            base_ppm *= 0.80
        elif renovation[i] == "Əla təmir":
            base_ppm *= 1.15

        # Metroya yaxınlıq effekti (qeyri-xətti: 2 dəq ≈ +10%, 25 dəq ≈ -4%)
        m = metro_distance_min[i]
        metro_factor = 0.20 * np.exp(-0.06 * m) + 0.92
        base_ppm *= metro_factor

        # Mərtəbə effekti: birinci və sonuncu mərtəbə biraz ucuz, orta-yuxarı biraz baha
        tf = total_floors[i]
        fl = floors[i]
        if fl == 1:
            base_ppm *= 0.92
        elif fl == tf and tf >= 5:
            base_ppm *= 0.95
        elif 0.35 <= (fl / tf) <= 0.78:
            base_ppm *= 1.035

        # Əlavə üstünlüklər
        if has_deed[i] == 1:
            base_ppm *= 1.07
        if has_elevator[i] == 1 and tf >= 6:
            base_ppm *= 1.04
        if has_parking[i] == 1:
            base_ppm *= 1.045

        # Böyük mənzillərdə m² qiyməti cüzi azalır (scale effect)
        area = area_sqm[i]
        scale_factor = 1.0 - max(0.0, (area - 90.0)) * 0.0009
        base_ppm *= max(0.84, scale_factor)

        # Qarşılıqlı təsir: Səbail/Nəsimi + Əla təmir + Yeni tikili əlavə premium
        if districts[i] in ("Səbail", "Nəsimi") and renovation[i] == "Əla təmir" and building_types[i] == "Yeni tikili":
            base_ppm *= 1.08

        noise = rng.normal(1.0, 0.055)
        total_price = base_ppm * area * noise
        total_price = max(38000.0, round(total_price / 500.0) * 500.0)
        prices.append(float(total_price))

    df = pd.DataFrame({
        "district": districts,
        "area_sqm": area_sqm,
        "rooms": rooms.astype(int),
        "floor": floors.astype(int),
        "total_floors": total_floors.astype(int),
        "building_type": building_types,
        "renovation": renovation,
        "metro_distance_min": metro_distance_min.astype(int),
        "has_deed": has_deed.astype(int),
        "has_elevator": has_elevator.astype(int),
        "has_parking": has_parking.astype(int),
        "price_azn": prices,
    })

    # Mərtəbənin həmişə total_floors-dan böyük olmamasını təmin et
    df["floor"] = np.minimum(df["floor"], df["total_floors"])
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def build_models(seed: int = 42) -> dict[str, Pipeline]:
    estimators = {
        "ridge": Ridge(alpha=2.0),
        "random_forest": RandomForestRegressor(
            n_estimators=130,
            max_depth=16,
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=160,
            learning_rate=0.07,
            max_depth=4,
            subsample=0.85,
            random_state=seed,
        ),
        "xgboost": XGBRegressor(
            n_estimators=200,
            learning_rate=0.06,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.2,
            reg_lambda=1.5,
            random_state=seed,
            n_jobs=1,
            objective="reg:squarederror",
        ),
    }
    return {
        name: Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", est)])
        for name, est in estimators.items()
    }


def compute_grouped_feature_importance(pipeline: Pipeline) -> list[dict]:
    """One-hot sütunları orijinal xüsusiyyət adları üzrə cəmləyir."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]

    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    all_names = cat_names + NUMERIC_FEATURES

    if hasattr(estimator, "feature_importances_"):
        raw_importances = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        raw_importances = np.abs(np.asarray(estimator.coef_, dtype=float))
    else:
        return []

    grouped = {col: 0.0 for col in FEATURE_COLUMNS}
    for name, value in zip(all_names, raw_importances):
        matched = False
        for col in CATEGORICAL_FEATURES:
            if name.startswith(f"{col}_"):
                grouped[col] += float(value)
                matched = True
                break
        if not matched and name in grouped:
            grouped[name] += float(value)

    total = sum(grouped.values()) or 1.0
    items = [
        {
            "feature": col,
            "label": FEATURE_LABELS_AZ[col],
            "importance": round(val / total, 4),
            "percent": round((val / total) * 100, 1),
        }
        for col, val in grouped.items()
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


def train_and_save(n_samples: int = 2000, seed: int = 42) -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(n_samples=n_samples, seed=seed)
    df.to_csv(DATASET_PATH, index=False, encoding="utf-8")

    X = df[FEATURE_COLUMNS]
    y = df["price_azn"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )

    pipelines = build_models(seed=seed)
    kf = KFold(n_splits=3, shuffle=True, random_state=seed)

    results = []
    fitted_models = {}
    predictions_on_test = {}

    for key, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        r2 = float(r2_score(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        rmse = float(root_mean_squared_error(y_test, y_pred))
        mape = float(np.mean(np.abs((y_test - y_pred) / y_test)) * 100.0)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=kf, scoring="r2")

        results.append({
            "key": key,
            "name": MODEL_LABELS_AZ[key],
            "r2": round(r2, 4),
            "mae": round(mae, 0),
            "rmse": round(rmse, 0),
            "mape": round(mape, 2),
            "cv_r2_mean": round(float(cv_scores.mean()), 4),
            "cv_r2_std": round(float(cv_scores.std()), 4),
        })
        fitted_models[key] = pipe
        predictions_on_test[key] = y_pred

    results.sort(key=lambda r: r["r2"], reverse=True)
    best_entry = results[0]
    best_key = best_entry["key"]
    best_pipeline = fitted_models[best_key]
    best_preds = predictions_on_test[best_key]

    joblib.dump(fitted_models, MODELS_PATH)
    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    # Diaqram üçün real vs proqnoz nöqtələri (120 təsadüfi test nümunəsi)
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(y_test), size=min(120, len(y_test)), replace=False)
    scatter_points = [
        {
            "actual": round(float(y_test.iloc[i]), 0),
            "predicted": round(float(best_preds[i]), 0),
            "district": str(X_test.iloc[i]["district"]),
            "area_sqm": float(X_test.iloc[i]["area_sqm"]),
            "error_pct": round(float((best_preds[i] - y_test.iloc[i]) / y_test.iloc[i] * 100.0), 1),
        }
        for i in sample_idx
    ]

    # Qiymət paylanması (histogram)
    hist_counts, hist_edges = np.histogram(y, bins=16)
    price_histogram = [
        {
            "min": round(float(hist_edges[i]), 0),
            "max": round(float(hist_edges[i + 1]), 0),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    # Rayonlar üzrə orta qiymət və m² qiyməti
    df_with_ppm = df.copy()
    df_with_ppm["price_per_sqm"] = df_with_ppm["price_azn"] / df_with_ppm["area_sqm"]
    district_stats = (
        df_with_ppm.groupby("district")
        .agg(
            count=("price_azn", "count"),
            avg_price=("price_azn", "mean"),
            avg_ppm=("price_per_sqm", "mean"),
            median_price=("price_azn", "median"),
        )
        .reset_index()
        .sort_values("avg_ppm", ascending=False)
    )
    district_summary = [
        {
            "district": str(row["district"]),
            "count": int(row["count"]),
            "avg_price": round(float(row["avg_price"]), 0),
            "avg_ppm": round(float(row["avg_ppm"]), 0),
            "median_price": round(float(row["median_price"]), 0),
        }
        for _, row in district_stats.iterrows()
    ]

    baseline_input = {
        "district": "Yasamal",
        "area_sqm": float(np.median(df["area_sqm"])),
        "rooms": int(np.median(df["rooms"])),
        "floor": int(np.median(df["floor"])),
        "total_floors": int(np.median(df["total_floors"])),
        "building_type": "Yeni tikili",
        "renovation": "Orta təmir",
        "metro_distance_min": int(np.median(df["metro_distance_min"])),
        "has_deed": 1,
        "has_elevator": 1,
        "has_parking": 0,
    }
    baseline_price = float(best_pipeline.predict(pd.DataFrame([baseline_input]))[0])

    metadata = {
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "dataset": {
            "rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "features_count": len(FEATURE_COLUMNS),
            "min_price": round(float(y.min()), 0),
            "max_price": round(float(y.max()), 0),
            "avg_price": round(float(y.mean()), 0),
            "median_price": round(float(y.median()), 0),
            "avg_ppm": round(float(df_with_ppm["price_per_sqm"].mean()), 0),
            "note": "Realistik Bakı bazar qanunauyğunluqları əsasında yaradılmış sintetik təlim dataseti.",
        },
        "best_model": best_entry,
        "models": results,
        "feature_importance": compute_grouped_feature_importance(best_pipeline),
        "scatter_points": scatter_points,
        "price_histogram": price_histogram,
        "district_stats": district_summary,
        "options": {
            "districts": list(DISTRICTS.keys()),
            "building_types": BUILDING_TYPES,
            "renovation_levels": RENOVATION_LEVELS,
        },
        "feature_labels": FEATURE_LABELS_AZ,
        "baseline_input": baseline_input,
        "baseline_price": round(baseline_price, 0),
        "presets": [
            {
                "label": "Nərimanov · Yeni 2 otaq",
                "values": {
                    "district": "Nərimanov",
                    "area_sqm": 78,
                    "rooms": 2,
                    "floor": 9,
                    "total_floors": 16,
                    "building_type": "Yeni tikili",
                    "renovation": "Əla təmir",
                    "metro_distance_min": 5,
                    "has_deed": 1,
                    "has_elevator": 1,
                    "has_parking": 1,
                },
            },
            {
                "label": "Səbail · Lüks 4 otaq",
                "values": {
                    "district": "Səbail",
                    "area_sqm": 165,
                    "rooms": 4,
                    "floor": 11,
                    "total_floors": 18,
                    "building_type": "Yeni tikili",
                    "renovation": "Əla təmir",
                    "metro_distance_min": 6,
                    "has_deed": 1,
                    "has_elevator": 1,
                    "has_parking": 1,
                },
            },
            {
                "label": "Yasamal · Köhnə 3 otaq",
                "values": {
                    "district": "Yasamal",
                    "area_sqm": 92,
                    "rooms": 3,
                    "floor": 5,
                    "total_floors": 9,
                    "building_type": "Köhnə tikili",
                    "renovation": "Orta təmir",
                    "metro_distance_min": 7,
                    "has_deed": 1,
                    "has_elevator": 1,
                    "has_parking": 0,
                },
            },
            {
                "label": "Suraxanı · Büdcə 1 otaq",
                "values": {
                    "district": "Suraxanı",
                    "area_sqm": 42,
                    "rooms": 1,
                    "floor": 2,
                    "total_floors": 5,
                    "building_type": "Köhnə tikili",
                    "renovation": "Təmirsiz",
                    "metro_distance_min": 19,
                    "has_deed": 1,
                    "has_elevator": 0,
                    "has_parking": 0,
                },
            },
        ],
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    return metadata


if __name__ == "__main__":
    print("Dataset yaradılır və 4 ML modeli öyrədilir...", flush=True)
    meta = train_and_save()
    best = meta["best_model"]
    print(f"Təlim tamamlandı! ({meta['dataset']['rows']} sətir, orta m²={meta['dataset']['avg_ppm']:,.0f} AZN)", flush=True)
    print(f"Ən yaxşı model: {best['name']} | R²={best['r2']} | MAE={best['mae']:,.0f} AZN | RMSE={best['rmse']:,.0f} AZN", flush=True)
    print("\nBütün modellər:", flush=True)
    for m in meta["models"]:
        print(f"  - {m['name']:<20} R²={m['r2']:.4f} | CV R²={m['cv_r2_mean']:.4f} | MAE={m['mae']:>8,.0f} AZN | MAPE={m['mape']:.2f}%", flush=True)
