[github-readme.md](https://github.com/user-attachments/files/36727260/github-readme.md)
# BakıƏmlak ML — Mənzil Qiyməti Proqnozlaşdırıcısı

Bakı şəhəri üzrə mənzil xüsusiyyətlərinə əsasən bazar qiymətini (`AZN`) proqnozlaşdıran end-to-end **Machine Learning** və **Flask** veb tətbiqidir. Layihə 4 fərqli reqressiya modelini eyni məlumat dəsti üzərində öyrədir, metrikalara görə müqayisə edir və ən yaxşı modeli interaktiv veb interfeys və REST API vasitəsilə təqdim edir.

## Layihə haqqında qısa icmal

* **Məqsəd:** Rayon, sahə (`m²`), otaq sayı, mərtəbə, binanın ümumi mərtəbə sayı, tikili növü, təmir səviyyəsi, metroya məsafə və əlavə üstünlüklər (çıxarış, lift, parkinq) əsasında mənzil qiymətini təxmin etmək.
* **Data və Preprocessing:** `OneHotEncoder` (kateqorik sütunlar) və `StandardScaler` (rəqəmsal sütunlar) `ColumnTransformer` və `Pipeline` daxilində birləşdirilərək data sızmasının (`data leakage`) qarşısı alınır.
* **İnteraktiv veb interfeys:** Canlı qiymət proqnozu, 4 modelin müqayisəsi, qiymət aralığı, baza mənzilə nisbətən xüsusiyyət təsirləri, model analiz qrafikləri, dataset filtrləmə və brauzerdən yenidən öyrətmə (`retrain`) imkanı.

## İstifadə olunan ML alqoritmləri və nəticələr

Məlumat dəsti (`2,000` sintetik sətir · `80/20` train/test bölgüsü və cross-validation) üzərində aşağıdakı 4 model sınaqdan keçirilib:

| Model | Test $R^2$ | CV $R^2$ | MAE (AZN) | RMSE (AZN) | MAPE | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **XGBoost Regressor** | **0.9780** | **0.9676** | **29,900** | **41,928** | **6.69%** | Seçilmiş ən yaxşı model |
| **Gradient Boosting** | 0.9777 | 0.9662 | 30,694 | — | 6.97% | Müqayisə modeli |
| **Random Forest** | 0.9424 | 0.9128 | 47,579 | — | 11.33% | Müqayisə modeli |
| **Ridge Regression** | 0.8922 | 0.8974 | 63,440 | — | 21.27% | Baza xətti model |

## İstifadə olunan kitabxanalar

* **Flask & Flask-CORS** — Veb server və REST API endpoint-ləri (`GET /`, `GET /api/health`, `GET /api/meta`, `POST /api/predict`, `GET /api/dataset`, `POST /api/retrain`).
* **scikit-learn** — `Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, `train_test_split`, `KFold`, `cross_val_score`, qiymətləndirmə metrikaları və `Ridge` / `RandomForestRegressor` / `GradientBoostingRegressor` modelləri.
* **XGBoost** — Yüksək dəqiqlikli gradient boosting reqressiya modeli (`XGBRegressor`).
* **pandas & numpy** — Cədvəl emalı, ədədi hesablamalar və sintetik dataset generasiyası.
* **joblib** — Öyrədilmiş modellərin diskə yazılması (`all_models.joblib`, `best_model.joblib`) və yüklənməsi.

## Layihə strukturu

```text
.
├── app.py                   # Flask tətbiqi, validasiya və REST API endpoint-ləri
├── train_model.py           # Dataset yaradılması, təlim, metrikalar və model ixracı
├── requirements.txt         # Python asılılıqları
├── data/
│   └── baku_apartments.csv  # Təlim məlumat dəsti
├── models/
│   ├── all_models.joblib    # Öyrədilmiş 4 modelin pipeline-ları
│   ├── best_model.joblib    # Ən yüksək R² skorlu model
│   └── metadata.json        # Metrikalar, xüsusiyyət əhəmiyyəti və qrafik məlumatları
├── templates/
│   └── index.html           # Veb interfeys şablonu
└── static/
    ├── styles.css           # İşıqlı / qaranlıq rejimli UI üslubları
    └── app.js               # İnteraktiv proqnoz, tarixçə və Canvas qrafikləri
```

## Quraşdırma və işə salma

1. Repozitoriyanı klonlayın və qovluğa keçin:

```bash
git clone <repo-url>
cd <repo-folder>
```

2. Lazımi kitabxanaları quraşdırın:

```bash
pip install -r requirements.txt
```

3. İstəyə bağlı olaraq modelləri sıfırdan öyrədin:

```bash
python train_model.py
```

4. Veb serveri işə salın:

```bash
python app.py
```

5. Brauzerdə açın:

```text
http://127.0.0.1:5000
```

## Qeyd

Mövcud `data/baku_apartments.csv` faylı real Bakı bazar dinamikasına uyğun qurulmuş sintetik təlim datasetidir; eyni sütun quruluşuna malik real elan məlumatları ilə əvəz edilərək yenidən öyrədilə bilər.
