# PCOS Prediction Using Machine Learning

### Comparative Model Evaluation, Feature Group Analysis, and Explainable AI

A machine learning research project investigating the prediction of Polycystic Ovary Syndrome (PCOS) using demographic, clinical, hormonal, and ultrasound-related features.

The project evaluates four classification algorithms using nested cross-validation, investigates the predictive contribution of different feature groups, and applies explainability techniques to understand model behavior.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Research Objectives](#research-objectives)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Methodology](#methodology)
- [Feature Groups](#feature-groups)
- [Machine Learning Models](#machine-learning-models)
- [Evaluation Metrics](#evaluation-metrics)
- [Experimental Results](#experimental-results)
- [Feature Importance and Explainability](#feature-importance-and-explainability)
- [Model Stability Analysis](#model-stability-analysis)
- [Visualizations](#visualizations)
- [Technologies](#technologies)
- [Installation and Reproducibility](#installation-and-reproducibility)
- [Limitations](#limitations)
- [Disclaimer](#disclaimer)

---

## Project Overview

Polycystic Ovary Syndrome (PCOS) is a complex endocrine disorder associated with reproductive, hormonal, and metabolic characteristics.

This project explores the application of supervised machine learning algorithms to PCOS classification using structured patient data.

The main focus is not only on predictive performance but also on understanding how different categories of patient information contribute to model predictions.

Four feature configurations were developed and evaluated using four classification algorithms. A nested cross-validation strategy was employed to assess model performance while reducing the risk of optimistic evaluation.

Model interpretation was further investigated using Permutation Feature Importance and SHAP (SHapley Additive exPlanations).

## Research Objectives

The main objectives of this project are:

1. Develop machine learning models for PCOS classification.
2. Investigate the contribution of demographic, clinical, hormonal, and ultrasound-related variables.
3. Compare the performance of different classification algorithms.
4. Evaluate model discrimination, classification performance, and probability calibration.
5. Investigate influential features using model explainability techniques.
6. Compare feature rankings obtained from Permutation Importance and SHAP.
7. Examine performance consistency across outer cross-validation folds.

## Dataset

The project uses the following dataset:

`PCOS_data_without_infertility.xlsx`

The dataset contains structured patient information, including demographic, anthropometric, clinical, hormonal, and ultrasound-related variables.

The target variable represents PCOS classification.

The dataset was prepared for analysis through data quality assessment, preprocessing, and exploratory data analysis.

**Note:** Dataset attribution and redistribution permissions should be verified before publicly sharing the original data file.

---

## Project Structure

~~~text
PCOS-Machine-Learning/
│
├── 01_Data_Audit.ipynb
├── 02_Exploratory_Data_Analysis.ipynb
├── 03_Preprocessing.ipynb
├── 04_Model _Training.ipynb
│
├── PCOS_data_without_infertility.xlsx
│
├── clinical_features_cramers_v.svg
│
├── feature_group_performance.png
├── feature_group_performance.svg
│
├── feature_group_stability.png
├── feature_group_stability.svg
│
├── permutation_shap_comparison.png
└── permutation_shap_comparison.svg
~~~

### Notebook Descriptions

| Notebook | Description |
|---|---|
| `01_Data_Audit.ipynb` | Initial dataset inspection, data quality assessment, missing-value analysis, and structural validation. |
| `02_Exploratory_Data_Analysis.ipynb` | Exploratory Data Analysis, feature distributions, relationships, and categorical feature association analysis. |
| `03_Preprocessing.ipynb` | Data cleaning, feature preparation, feature group construction, and preprocessing pipeline development. |
| `04_Model _Training.ipynb` | Model development, nested cross-validation, hyperparameter optimization, performance evaluation, Permutation Feature Importance, SHAP analysis, and stability assessment. |

### Notebook Execution Order

Run the notebooks in the following order:

1. `01_Data_Audit.ipynb`
2. `02_Exploratory_Data_Analysis.ipynb`
3. `03_Preprocessing.ipynb`
4. `04_Model _Training.ipynb`

---

## Methodology

The project follows a structured machine learning workflow:

1. Data auditing and quality assessment
2. Exploratory Data Analysis (EDA)
3. Categorical feature association analysis
4. Feature group construction
5. Machine learning pipeline development
6. Hyperparameter optimization
7. Nested cross-validation
8. Model performance evaluation
9. Permutation Feature Importance
10. SHAP-based model interpretation
11. Cross-fold performance stability analysis

### Nested Cross-Validation

A five-fold outer cross-validation strategy was used for model evaluation.

The inner cross-validation loop was used for hyperparameter optimization, while the outer loop provided an estimate of model performance on held-out observations.

The general structure can be expressed as:

$$
CV_{\mathrm{outer}} = \{(T_k,E_k)\}_{k=1}^{5}
$$

where:

- $T_k$ represents the training partition.
- $E_k$ represents the corresponding outer evaluation partition.
- $k$ denotes the outer fold.

Hyperparameter selection was performed within the training partition of each outer fold.

Preprocessing operations were implemented using machine learning pipelines to support consistent application during model training and evaluation.

---

## Feature Groups

Four feature configurations were designed to investigate the contribution of different categories of patient information.

| Feature Group | Description |
|---|---|
| F0 | Baseline demographic and anthropometric features |
| F1 | Baseline features combined with clinical features |
| F2 | Clinical and hormonal features |
| F3 | Clinical, hormonal, and ultrasound-related features |

The comparison between these groups provides insight into the predictive contribution of additional clinical information.

In particular, the comparison between F2 and F3 investigates the incremental predictive contribution associated with ultrasound-related variables.

---

## Machine Learning Models

Four supervised classification algorithms were implemented.

### 1. Logistic Regression

A linear classification algorithm used as a baseline model.

### 2. Random Forest

An ensemble learning algorithm that combines multiple decision trees to improve classification performance and capture nonlinear relationships.

### 3. Support Vector Machine (SVM)

A supervised learning algorithm that identifies decision boundaries between classes using support vectors.

### 4. XGBoost

An optimized gradient boosting algorithm based on sequentially constructed decision trees.

All four algorithms were evaluated across the same feature group configurations.

---

## Evaluation Metrics

Model performance was evaluated using seven complementary metrics.

| Metric | Description |
|---|---|
| ROC-AUC | Measures the model's ability to distinguish between positive and negative classes |
| PR-AUC | Evaluates precision-recall performance |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of actual positive cases correctly identified |
| Specificity | Proportion of actual negative cases correctly identified |
| F1-score | Harmonic mean of precision and recall |
| Brier Score | Measures the accuracy of probabilistic predictions |

The F1-score is calculated as:

$$
F_1 = 2 \times
\frac{\mathrm{Precision}\times\mathrm{Recall}}
{\mathrm{Precision}+\mathrm{Recall}}
$$

The Brier Score is calculated as:

$$
BS = \frac{1}{N}
\sum_{i=1}^{N}(p_i-y_i)^2
$$

where:

- $N$ is the number of observations.
- $p_i$ is the predicted probability.
- $y_i$ is the actual binary outcome.

Higher ROC-AUC, PR-AUC, Precision, Recall, Specificity, and F1-score values indicate better performance, whereas lower Brier Scores indicate better probabilistic accuracy.

---

## Experimental Results

### Overall Feature Group Comparison

The following table presents the mean performance across the four classification algorithms for each feature group.

| Feature Group | ROC-AUC | PR-AUC | F1-score | Recall | Specificity | Brier Score |
|---|---:|---:|---:|---:|---:|---:|
| F0 | 0.6396 | 0.4955 | 0.4068 | 0.4181 | 0.7536 | 0.2252 |
| F1 | 0.8718 | 0.7948 | 0.7416 | 0.7674 | 0.8530 | 0.1376 |
| F2 | 0.8735 | 0.7944 | 0.7270 | 0.7420 | 0.8551 | 0.1392 |
| F3 | **0.9526** | **0.9258** | **0.8461** | **0.8588** | **0.9170** | **0.0833** |

F3 achieved the highest average performance across the evaluated feature configurations.

A substantial improvement was observed between F0 and F1. The addition of hormonal features in F2 resulted in relatively minor changes, whereas the inclusion of ultrasound-related features in F3 was associated with a considerable improvement in predictive performance.

### Best Performing Feature Configuration

Random Forest achieved the highest mean ROC-AUC and PR-AUC in F3.

| Metric | Random Forest (F3) |
|---|---:|
| ROC-AUC | 0.9600 ± 0.0136 |
| PR-AUC | 0.9359 ± 0.0189 |
| Precision | 0.8412 ± 0.0470 |
| Recall | 0.8646 ± 0.0731 |
| Specificity | 0.9204 ± 0.0243 |
| F1-score | 0.8517 ± 0.0500 |
| Brier Score | 0.0928 ± 0.0053 |

These results represent performance under the evaluated nested cross-validation framework.

### F2 vs. F3: Contribution of Ultrasound-Related Features

The comparison between F2 and F3 showed improvements across all four algorithms.

| Model | ROC-AUC Improvement | PR-AUC Improvement | F1 Improvement |
|---|---:|---:|---:|
| Logistic Regression | +0.0783 | +0.1267 | +0.1168 |
| Random Forest | +0.0725 | +0.1304 | +0.1066 |
| SVM | +0.0808 | +0.1270 | +0.1127 |
| XGBoost | +0.0848 | +0.1415 | +0.1405 |

XGBoost demonstrated the largest improvement in ROC-AUC, PR-AUC, and F1-score between these two feature configurations.

The findings suggest that ultrasound-related variables provided substantial additional predictive information within this dataset.

---

## Feature Importance and Explainability

Two complementary explainability approaches were applied to investigate the contribution of individual features.

### 1. Permutation Feature Importance

Permutation Feature Importance was used to evaluate the effect of individual features on model performance.

The importance of a feature was estimated by measuring the change in model performance after randomly permuting that feature.

The analysis was conducted across the outer evaluation folds.

The most influential features in the F3 Random Forest analysis included:

1. Follicle No. (R)
2. Follicle No. (L)
3. Hair growth
4. Skin darkening
5. Cycle characteristics
6. Weight gain
7. AMH levels

### 2. SHAP Analysis

SHAP was used to investigate the contribution of individual features to model predictions.

TreeExplainer was applied to the Random Forest model, and SHAP values were calculated for the positive class across the five outer folds.

The aggregated analysis identified the following features as having the highest mean absolute SHAP values.

| Feature | Mean Absolute SHAP |
|---|---:|
| Follicle No. (R) | 0.091742 |
| Follicle No. (L) | 0.054331 |
| Skin darkening | 0.038143 |
| Weight gain | 0.035273 |
| Hair growth | 0.034531 |
| Fast food consumption | 0.026634 |
| AMH | 0.017816 |
| Cycle characteristics | 0.017679 |
| Pimples | 0.015408 |
| Cycle length | 0.011355 |

The two follicle-count variables consistently appeared among the most influential features in both explainability approaches.

### 3. Permutation Importance vs. SHAP

The feature rankings obtained from Permutation Feature Importance and SHAP were compared to examine their agreement.

Both methods identified follicle counts from the right and left ovaries as the two most influential features.

Other clinical variables, including skin darkening, weight gain, and hair growth, also ranked highly in both analyses.

The comparison highlights the complementary nature of these methods: permutation importance evaluates the effect of feature shuffling on predictive performance, whereas SHAP estimates feature contributions to individual predictions.

---

## Model Stability Analysis

Model stability was assessed by calculating the mean and standard deviation of performance metrics across the five outer cross-validation folds.

### ROC-AUC — Mean ± Standard Deviation

| Feature Group | Logistic Regression | Random Forest | SVM | XGBoost |
|---|---:|---:|---:|---:|
| F0 | 0.6406 ± 0.0595 | 0.6443 ± 0.0792 | 0.6558 ± 0.0810 | 0.6178 ± 0.0542 |
| F1 | 0.8714 ± 0.0313 | 0.8840 ± 0.0288 | 0.8649 ± 0.0333 | 0.8669 ± 0.0237 |
| F2 | 0.8722 ± 0.0309 | 0.8875 ± 0.0304 | 0.8637 ± 0.0320 | 0.8706 ± 0.0301 |
| F3 | 0.9505 ± 0.0047 | **0.9600 ± 0.0136** | 0.9445 ± 0.0035 | 0.9554 ± 0.0126 |

### PR-AUC — Mean ± Standard Deviation

| Feature Group | Logistic Regression | Random Forest | SVM | XGBoost |
|---|---:|---:|---:|---:|
| F0 | 0.4769 ± 0.0963 | 0.5040 ± 0.1029 | 0.5301 ± 0.1061 | 0.4711 ± 0.0311 |
| F1 | 0.7921 ± 0.0879 | 0.8040 ± 0.0738 | 0.7979 ± 0.0747 | 0.7850 ± 0.0675 |
| F2 | 0.7982 ± 0.0824 | 0.8055 ± 0.0678 | 0.7902 ± 0.0787 | 0.7835 ± 0.0668 |
| F3 | 0.9249 ± 0.0169 | **0.9359 ± 0.0189** | 0.9172 ± 0.0130 | 0.9250 ± 0.0248 |

Random Forest achieved the highest mean ROC-AUC and PR-AUC in F3.

SVM demonstrated the lowest standard deviation for both metrics in the same feature group, indicating comparatively consistent performance across outer folds.

These findings distinguish average predictive performance from fold-to-fold consistency.

---

## Visualizations

The repository includes the following visual outputs.

### 1. Categorical Clinical Feature Associations

Cramér's V was used to examine associations between categorical clinical features.

### 2. Feature Group Performance

Comparison of predictive performance across F0, F1, F2, and F3.

![Feature Group Performance](feature_group_performance.png)

[View vector version (SVG)](feature_group_performance.svg)

### 3. Model Stability

Mean performance and standard deviation across outer cross-validation folds.

![Feature Group Stability](feature_group_stability.png)

[View vector version (SVG)](feature_group_stability.svg)

### 4. Permutation Importance vs. SHAP

Comparison of feature rankings obtained from the two explainability approaches.

![Permutation and SHAP Comparison](permutation_shap_comparison.png)

[View vector version (SVG)](permutation_shap_comparison.svg)

---

## Technologies

The project was developed using Python and the following libraries:

| Technology | Application |
|---|---|
| Python | Main programming language |
| NumPy | Numerical operations |
| Pandas | Data manipulation and analysis |
| Matplotlib | Data visualization |
| Scikit-learn | Preprocessing, classification, model selection, and evaluation |
| XGBoost | Gradient boosting classification |
| SHAP | Model explainability |
| Jupyter Notebook | Interactive development and analysis |

---

## Installation and Reproducibility

### Requirements

Python 3 and the required Python libraries must be installed.

The main dependencies include:

~~~bash
pip install numpy pandas matplotlib scikit-learn shap xgboost openpyxl jupyter
~~~

### Clone the Repository

~~~bash
git clone <repository-url>
cd PCOS-Machine-Learning
~~~

### Launch Jupyter Notebook

~~~bash
jupyter notebook
~~~

Run the notebooks in the following order:

1. `01_Data_Audit.ipynb`
2. `02_Exploratory_Data_Analysis.ipynb`
3. `03_Preprocessing.ipynb`
4. `04_Model _Training.ipynb`

Ensure that the dataset is available in the expected working directory before executing the notebooks.

---

## Limitations

Several limitations should be considered when interpreting the findings:

- The analysis is based on a single available dataset.
- Independent external validation has not been established.
- The dataset may not fully represent the diversity of clinical populations.
- Ultrasound-related variables may overlap with diagnostic criteria used to define PCOS labels, potentially introducing diagnostic incorporation bias.
- Feature importance and SHAP values describe model behavior and do not establish causal relationships.
- High cross-validation performance does not necessarily imply equivalent performance in independent clinical populations.
- Further evaluation is required before considering clinical applications.

## Disclaimer

This project is intended for educational and research purposes only.

It is not a medical diagnostic tool and should not be used to diagnose PCOS, replace professional medical assessment, or guide clinical decisions.

---

## Future Work

Potential directions for further research include:

- External validation using independent datasets.
- Evaluation across more diverse patient populations.
- Further investigation of diagnostic incorporation bias.
- Probability calibration and decision-threshold analysis.
- Development of a reproducible prediction interface following appropriate validation.

---

**Project Areas:** Machine Learning · Healthcare Analytics · Binary Classification · Nested Cross-Validation · Explainable AI · SHAP · Model Evaluation