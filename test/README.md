# BakıƏmlak ML — Mənzil Qiyməti Proqnozlaşdırıcısı

Bakı şəhəri üzrə mənzil qiymətlərini proqnozlaşdıran tam (backend + frontend) Machine Learning layihəsidir. 4 fərqli reqressiya modelini eyni dataset üzərində öyrədib müqayisə edir və nəticələri interaktiv veb interfeysdə göstərir.

## Layihənin strukturu

```text
test/
├── app.py                   # Flask server və REST API endpoint-ləri
├── train_model.py           # Dataset generatoru və 4 ML modelin təlim skripti
├── requirements.txt         # Lazımi Python paketləri
├── data/
│   └── baku_apartments.csv  # Təlim dataseti (2,000 sətir, sintetik)
├── models/
│   ├── all_models.joblib    # Öyrədilmiş 4 modelin pipeline-ları
│   ├── best_model.joblib    # Ən yüksək R² skorlu model
│   └── metadata.json        # Metrikalar, xüsusiyyət əhəmiyyəti və diaqram datası
├── templates/
│   └── index.html           # Əsas HTML səhifə (Azərbaycan dilində)
└── static/
    ├── styles.css           # İşıqlı / qaranlıq rejimli müasir UI dizaynı
    └── app.js               # İnteraktiv proqnoz, tarixçə və Canvas diaqramları
```

## Quraşdırma və işə salma

1. Paketləri quraşdırın (artıq quraşdırılıbsa bu addımı ötürə bilərsiniz):

```bash
pip install -r requirements.txt
```

2. Modelləri yenidən öyrətmək üçün (hazır `models/` faylları artıq yaradılıb):

```bash
python train_model.py
```

3. Veb tətbiqi işə salın:

```bash
python app.py
```

4. Brauzerdə açın:

```text
http://127.0.0.1:5000
```

## Modellərin nəticələri (2,000 sətir · 80/20 bölgü)

| Model | Test R² | 5-Fold CV R² | MAE (AZN) | RMSE (AZN) | MAPE |
|---|---:|---:|---:|---:|---:|
| **XGBoost Regressor** *(seçilmiş)* | **0.9780** | **0.9676** | **29,900** | **41,928** | **6.69%** |
| Gradient Boosting | 0.9777 | 0.9662 | 30,694 | — | 6.97% |
| Random Forest | 0.9424 | 0.9128 | 47,579 | — | 11.33% |
| Ridge Regression | 0.8922 | 0.8974 | 63,440 | — | 21.27% |

## API endpoint-ləri

- `GET /` — İnteraktiv frontend səhifəsi
- `GET /api/health` — Server və model statusu
- `GET /api/meta` — Model metrikaları, xüsusiyyət əhəmiyyəti, rayon statistikaları və diaqram məlumatları
- `POST /api/predict` — Verilmiş mənzil parametrlərinə görə 4 modelin proqnozu, interval və amil təsirləri
- `GET /api/dataset?district=all&building_type=all&limit=30` — Filtrlənmiş dataset önizləməsi
- `POST /api/retrain` — Dataset və 4 modeli brauzerdən yenidən öyrətmək

## İnteraktiv imkanlar

- **Proqnoz bölməsi**: Sürətli nümunə şablonları, slayderlərlə canlı qiymət yeniləməsi, 4 modelin eyni mənzil üzrə müqayisəsi, baza mənzilə nisbətən xüsusiyyət təsir diaqramı və brauzerdə saxlanılan proqnoz tarixçəsi.
- **Model Analizi bölməsi**: KPI kartları, model müqayisə cədvəli, xüsusiyyət əhəmiyyəti, interaktiv *Real vs Proqnoz* scatter diaqramı, rayonlar üzrə orta `AZN/m²` qrafiki və qiymət histogramı.
- **Dataset bölməsi**: Rayon/tikili filtrləri, statistika kartları və modeli yenidən öyrətmək düyməsi.
- **Xarici CDN yoxdur**: Bütün CSS, JS və diaqramlar lokaldır — internetsiz də işləyir.
- **Qeyd**: `data/baku_apartments.csv` real Bakı bazar qanunauyğunluqları əsasında yaradılmış sintetik təlim datasetidir; eyni sütunlarla real elan məlumatları ilə əvəz edilə bilər.
