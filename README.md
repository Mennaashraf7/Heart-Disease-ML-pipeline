# Heart Disease Prediction — Comprehensive Machine Learning Pipeline

A full end-to-end machine learning pipeline built on the UCI Heart Disease dataset, covering data preprocessing, dimensionality reduction, feature selection, supervised classification, unsupervised clustering, hyperparameter tuning, and (optionally) live deployment via a Streamlit web app.

## Project Overview

This project analyzes and predicts heart disease risk using clinical and demographic data. It walks through the full machine learning workflow:

1. Data cleaning and preprocessing
2. Dimensionality reduction with PCA
3. Feature selection (Random Forest importance, RFE, Chi-Square)
4. Supervised classification (Logistic Regression, Decision Tree, Random Forest, SVM)
5. Unsupervised clustering (K-Means, Hierarchical) compared against true labels
6. Hyperparameter tuning (GridSearchCV, RandomizedSearchCV)
7. Model export for deployment
8. *(Bonus)* Streamlit UI for real-time predictions
9. *(Bonus)* Public deployment via Ngrok

## Dataset

Source: [UCI Machine Learning Repository — Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+Disease)

The dataset includes 13 clinical features (age, sex, chest pain type, blood pressure, cholesterol, etc.) used to predict the presence of heart disease.

## Project Structure

```
Heart_Disease_Project/
│── data/
│   ├── heart_disease.csv                        # Raw dataset
│   ├── heart_disease_cleaned.csv                 # After preprocessing (Notebook 1)
│   ├── heart_disease_pca.csv                     # After PCA (Notebook 2)
│   ├── heart_disease_selected_features.csv       # After feature selection (Notebook 3) — used for modeling
│   ├── heart_disease_with_clusters.csv           # After clustering (Notebook 5)
│── notebooks/
│   ├── 01_data_preprocessing.ipynb
│   ├── 02_pca_analysis.ipynb
│   ├── 03_feature_selection.ipynb
│   ├── 04_supervised_learning.ipynb
│   ├── 05_unsupervised_learning.ipynb
│   ├── 06_hyperparameter_tuning.ipynb
│── models/
│   ├── final_model.pkl                           # Final tuned model (Random Forest)
│── results/
│   ├── evaluation_metrics.csv                    # Baseline model performance (Notebook 4)
│   ├── evaluation_metrics_final.csv              # Tuned model performance (Notebook 6)
│── ui/
│   ├── app.py                                    # Streamlit UI [Bonus]
│── deployment/
│   ├── ngrok_setup.txt                           # Ngrok deployment steps [Bonus]
│── README.md
│── requirements.txt
│── .gitignore
```

## Methodology & Results

### 1. Data Preprocessing
- Missing values in `ca` and `thal` handled by removal
- Categorical variables one-hot encoded
- Numerical features standardized with `StandardScaler`
- EDA performed with histograms, correlation heatmaps, and boxplots

### 2. Dimensionality Reduction (PCA)
- Principal components selected to retain 95% of explained variance
- Cumulative variance and 2D component scatter plots generated

### 3. Feature Selection
- Combined Random Forest feature importance, Recursive Feature Elimination (RFE), and Chi-Square test
- Final features selected based on agreement across at least two of the three methods

### 4. Supervised Learning — Baseline Results

| Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|
| SVM | 0.885 | 0.839 | 0.929 | 0.881 |
| Random Forest | 0.885 | 0.839 | 0.929 | 0.881 |
| Logistic Regression | 0.852 | 0.806 | 0.893 | 0.847 |
| Decision Tree | 0.705 | 0.656 | 0.750 | 0.700 |

SVM and Random Forest performed best on baseline evaluation, evaluated using Accuracy, Precision, Recall, F1-score, and ROC-AUC.

### 5. Unsupervised Learning — Clustering
- K-Means (K=2, chosen via elbow method) and Hierarchical Clustering (Ward linkage) applied to the feature set
- Compared against true disease labels using Adjusted Rand Index (ARI):
  - K-Means ARI: 0.354
  - Hierarchical ARI: 0.253
- Results indicate moderate, meaningful structure in the data aligned with disease status, though clustering does not perfectly recover labels (expected, since it is unsupervised)

### 6. Hyperparameter Tuning
- Random Forest and SVM tuned via `GridSearchCV`
- Logistic Regression tuned via `RandomizedSearchCV`
- All models tuned using 5-fold cross-validation, optimized for F1-score
- **Final selected model: Random Forest (Tuned)**

### 7. Model Export
- Final tuned model saved as `models/final_model.pkl` using `joblib`

## How to Run

### Notebooks
1. Clone this repository
2. Install dependencies: `pip install -r requirements.txt`
3. Open notebooks in Jupyter or Google Colab and run in order (01 → 06)

### Streamlit App *(Bonus)*
```bash
cd ui
streamlit run app.py
```

### Public Deployment via Ngrok *(Bonus)*
See `deployment/ngrok_setup.txt` for step-by-step instructions.

## Tools & Libraries

- **Language:** Python
- **Data Handling:** Pandas, NumPy
- **Modeling:** Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Deployment:** Streamlit, Ngrok

## Author

Mennatallah Ashraf
Sprints X Microsoft project — Comprehensive Machine Learning Full Pipeline on Heart Disease UCI Dataset
