# 🔬 Breast Cancer Tumor Classifier

A machine learning web application that classifies breast tumors 
as **Malignant** or **Benign** using Random Forest, with SHAP 
explainability to show **why** the model made each prediction.

[https://breast-cancer-app-lcyuavhwplvyywx77hwchj.streamlit.app/](https://breast-cancer-app-lcyuavhwplvyywx77hwchj.streamlit.app/)
---

## 🎯 Problem Statement

Breast cancer is one of the most common cancers worldwide. 
Early and accurate diagnosis is critical — **missing a malignant 
tumor (false negative) is far more dangerous than a false alarm**.

This project builds a classifier that:
- Predicts malignancy from cell nucleus measurements
- Prioritises **recall** to minimise missed cancer cases
- Explains every prediction using SHAP values
- Deploys as an interactive web app for clinical use

---

## 📊 Dataset

**Wisconsin Breast Cancer Dataset**
- 569 patient records
- 30 features (cell nucleus measurements)
- Target: Malignant (1) or Benign (0)
- Class distribution: 63% Benign, 37% Malignant

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Scikit-learn | Model training |
| Random Forest | Classification algorithm |
| SHAP | Model explainability |
| Streamlit | Web app deployment |
| Pandas / NumPy | Data processing |
| Matplotlib / Seaborn | Visualisation |

---

## 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|----|---------|
| Logistic Regression | 96.5% | 97.5% | 92.9% | 95.1% | — |
| **Random Forest** | **97.4%** | **100%** | **92.9%** | **96.3%** | **0.99** |

**Why Random Forest?**
Random Forest outperforms Logistic Regression on all key metrics.
More importantly, it produces fewer false negatives — critical in 
medical diagnosis where missing a malignant tumor is dangerous.

---

## 🔍 Key Findings

**Most important features for predicting malignancy:**
- `concave_points_worst` — sharpness of tumor border
- `perimeter_worst` — tumor size at largest measurement  
- `radius_worst` — tumor radius at largest measurement
- `area_worst` — tumor area at largest measurement

These features all describe **size and shape irregularity** — 
which matches medical understanding. Malignant tumors are larger 
and have irregular, jagged borders.

**SHAP Explainability:**
Every prediction comes with a SHAP waterfall plot showing exactly 
which features pushed the model toward Malignant or Benign — 
making this model usable in real clinical settings.

---

## 🚀 How to Run Locally

```bash
git clone https://github.com/anaghanadiger/breast-cancer-app
cd breast-cancer-app
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Project Structure

```text
breast-cancer-app/
│
├── app.py
├── model.pkl
├── scaler.pkl
├── requirements.txt
├── README.md
│
├── images/
│   ├── home.png

<img width="1299" height="575" alt="image" src="https://github.com/user-attachments/assets/96ffcd97-e2e6-422c-bfa6-9676bd9b2583" />



│   ├── prediction.png

<img width="1047" height="592" alt="image" src="https://github.com/user-attachments/assets/bfdbf3b6-36f4-44c0-8e74-fb86560b0b65" />



│   └── shap_explanation.png
│
└── notebooks/
    └── Breast_Cancer_Classifier.ipynb
```
