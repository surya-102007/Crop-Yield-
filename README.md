# 🌾 Crop Yield Prediction System

## 📌 Project Overview

The **Crop Yield Prediction System** is a Machine Learning and Flask-based web application developed to analyze agricultural data and predict crop yield.

The project follows a complete Machine Learning workflow starting from dataset understanding and exploratory data analysis (EDA), followed by data cleaning, missing-value handling, categorical encoding, feature scaling, model training, model evaluation, and finally crop-yield prediction through a web interface.

The system provides a user-friendly dashboard where users can explore the dataset, understand preprocessing techniques, visualize important patterns, compare machine learning models, and generate crop-yield predictions.

---

# 🎯 Project Objectives

The main objectives of this project are:

- To understand and analyze the crop-yield dataset.
- To identify numerical and categorical attributes.
- To detect missing values and duplicate records.
- To perform Exploratory Data Analysis (EDA).
- To study relationships between different agricultural attributes.
- To apply different missing-value imputation techniques.
- To compare different categorical encoding techniques.
- To perform feature scaling and normalization.
- To prepare a final dataset for Machine Learning.
- To train multiple regression models.
- To evaluate and compare model performance.
- To save trained Machine Learning models.
- To provide crop-yield prediction through a Flask web application.
- To present the complete workflow using an interactive web interface.

---

# 🗂️ Project Structure

```text
crop_yield_prediction/
│
├── .venv/
│
├── dataset/
│   ├── crop_yield_raw.csv
│   │
│   ├── crop_yield_clean_mean.csv
│   ├── crop_yield_clean_median.csv
│   ├── crop_yield_clean_mode.csv
│   │
│   ├── crop_yield_label_encode.csv
│   ├── crop_yield_one_hot_encode.csv
│   ├── crop_yield_ordinal_encode.csv
│   ├── crop_yield_target_encode.csv
│   ├── crop_yield_embedding_encode.csv
│   │
│   ├── crop_yield_minmax_standard_normalized.csv
│   │
│   └── crop_yield_final_preprocess.csv
│
├── notebooks/
│   ├── Load_dataset_identify_missing_values.ipynb
│   └── Crop_Yield_EDA.ipynb
│
├── src/
│   │
│   ├── load_understand_dataset_M1.py
│   ├── Dataset_Load_identify_missing_values_M1.py
│   ├── EDA_Analysis_M1.py
│   ├── Correlation_Matrix_heatmap_boxplots_M1.py
│   │
│   ├── clean_del_mean_model_missing_imputer_M2.py
│   ├── clean_median_missing_imputer_M2.py
│   ├── clean_mode_missing_imputer_M2.py
│   │
│   ├── clean_label_encode_M2.py
│   ├── clean_one_hot_encode_M2.py
│   ├── clean_ordinal_encode_M2.py
│   ├── clean_target_encode_M2.py
│   ├── clean_embedding_encode_M2.py
│   │
│   ├── clean_minmax_stand_norma_M2.py
│   ├── final_preprocess_M2.py
│   │
│   ├── train_models_M3.py
│   ├── evaluate_models_M3.py
│   └── prediction_M3.py
│
├── models/
│   ├── linear_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   ├── gradient_boosting.pkl
│   └── scaler.pkl
│
├── outputs/
│   │
│   ├── EDA_Analysis_Outputs/
│   │   ├── Statistical_Summary.csv
│   │   ├── Correlation_Matrix.csv
│   │   ├── Correlation_Heatmap.png
│   │   ├── Missing_Values_Heatmap.png
│   │   ├── Pairplot.png
│   │   ├── Target_Distribution.png
│   │   ├── Histograms/
│   │   ├── Boxplots/
│   │   ├── Countplots/
│   │   └── Scatterplots/
│   │
│   ├── Boxplots_correlation/
│   │   ├── correlation_heatmap.png
│   │   └── boxplots/
│   │
│   ├── model_evaluation/
│   │   ├── model_comparison.csv
│   │   ├── actual_vs_predicted.png
│   │   ├── residual_plot.png
│   │   └── feature_importance.png
│   │
│   └── reports/
│       └── crop_yield_report.csv
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── about.html
│   ├── dataset.html
│   ├── preprocessing.html
│   ├── visualization.html
│   ├── models.html
│   ├── prediction.html
│   ├── dashboard.html
│   ├── reports.html
│   └── contact.html
│
├── static/
│   └── style.css
│
├── app.py
│
├── main.py
│
└── README.md