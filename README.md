# Tran Thi Ngoc Anh · Data Analyst portfolio ✿

**👉 View the deck: https://ttna82.github.io/portfoliodetranthingocanh/**
Available in English, French and Vietnamese.

Data Analyst in Toulouse (BI, automation & AI). Each project below has its own folder with a summary and the original work.

| # | Project | Tools |
|---|---------|-------|
| 01 | [📡 Market Intelligence Hub](projects/01-market-intelligence-hub) · Master’s thesis at Skywise (Airbus) | Apps Script, Salesforce, Qlik Sense, Power BI |
| 02 | [🥈 Credit Risk Datathon](projects/02-datathon-credit-risk) · 2nd of 30+ teams | Python, LightGBM, XGBoost, CatBoost |
| 03 | [📞 Telecom Churn Prediction](projects/03-telecom-churn-prediction) | Python, scikit-learn, SMOTE, SHAP |
| 04 | [🖼️ AI vs Human Image Detector](projects/04-ai-vs-human-images) | Python, scikit-learn, HistGradientBoosting |
| 05 | [👥 HR Attrition Analytics App](projects/05-hr-attrition-app) | Python, Streamlit, scikit-learn |
| 06 | [📦 Procurement Dashboard Mockup](projects/06-procurement-dashboard-qlik) | Qlik Sense |
| 07 | [🏠 French Real Estate Prices](projects/07-french-real-estate-tableau) | Tableau |
| 08 | [✈️ Mauritius Airport Traffic Forecast](projects/08-mauritius-airport-forecast) | R, SARIMA |
| 09 | [🌍 European Trip Recommender](projects/09-european-trip-recommender) | Python, NLP, cosine similarity |
| 10 | [🩺 Cancer Prediction](projects/10-cancer-prediction) | Python, scikit-learn |
| 11 | [🎮 Dumb Ways to AI](projects/11-dumb-ways-to-ai) | HTML, CSS, JavaScript |

### More code from my coursework

| # | Project | Tools |
|---|---------|-------|
| 12 | [🏘️ Toulouse Real Estate with PySpark](projects/12-toulouse-real-estate-pyspark) | PySpark, Spark MLlib |
| 13 | [💼 CareerMatch Job Search Engine](projects/13-careermatch-job-search) | R, text mining, cosine similarity |
| 14 | [🏔️ Scene Classification with a CNN](projects/14-scene-classification-cnn) | TensorFlow / Keras |
| 15 | [✍️ Handwritten Character Recognition](projects/15-handwritten-characters-cnn) | TensorFlow / Keras |
| 16 | [🎵 Song Emotion Classifier](projects/16-music-emotion-ann) | TensorFlow / Keras |

Projects 03, 04, 08 and 10 also include their source code in a `code/` folder.

### 📂 Datasets to upload

The code is here, but the datasets are not. Each project below needs its file(s) uploaded before the code can run:

| Project | File(s) to upload | Where |
|---------|-------------------|-------|
| 03 Telecom churn | `churn-bigml-80.csv`, `churn-bigml-20.csv` | `projects/03-telecom-churn-prediction/data/` |
| 04 AI vs human images | `group4.zip`, `labels_group4(in).csv` | Google Drive: `MyDrive/Ai and Big Data Project/` |
| 08 Mauritius forecast | `Mauritius-Island-2008-2017.xlsx` | `projects/08-mauritius-airport-forecast/data/` |
| 10 Cancer prediction | `CancerPrediction_DTEnsemble.csv` | `projects/10-cancer-prediction/data/` |
| 12 Toulouse real estate | `project_data_real_estate_toulouse_and_suburbs.csv` | `projects/12-toulouse-real-estate-pyspark/data/` |
| 13 CareerMatch | `Data good.xlsx` | `projects/13-careermatch-job-search/data/` |
| 16 Song emotion | `Acoustic Features.csv` | `projects/16-music-emotion-ann/data/` |

Projects 14 and 15 need no upload: they download their datasets from Kaggle.

📫 ngocanhtranthi820@gmail.com · [LinkedIn](https://www.linkedin.com/in/tran-thi-ngoc-anh) · [GitHub](https://github.com/ttna82)

---

## Publishing

The deck is a static page (`index.html` + `assets/`). Text for all three languages lives in `assets/content.js`.

- **Automatic:** every push to `main` runs `.github/workflows/pages.yml`, which checks the links and deploys to GitHub Pages.
- **One-time setup:** repository Settings → Pages → Source: **GitHub Actions** (or `python scripts/publish.py setup`).
- **Python helper:**
  ```bash
  python scripts/publish.py preview   # local preview at http://localhost:8000
  python scripts/publish.py check     # verify all linked files exist
  python scripts/publish.py publish   # check, commit, push → deploys
  ```
