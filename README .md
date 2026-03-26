#  Support Vector Machine (SVM) for Classification

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)



##  Project Overview

This project implements a **Support Vector Machine (SVM)** classifier on the classic **Iris dataset** to classify flower species based on petal and sepal measurements. Two kernel functions — **Linear** and **RBF (Radial Basis Function)** — are trained, visualised, and compared across multiple evaluation metrics.

This is **Task 2** of the Machine Learning series.



##  Objectives

- Train an SVM model on a labeled dataset
- Compare performance across **Linear** and **RBF** kernels
- Visualise the **decision boundary** in 2D feature space
- Evaluate the model using **Accuracy**, **Precision**, **Recall**, and **AUC**



##  Project Structure


Task2_SVM/
│
├── SVM_Iris_Classification.ipynb   # Main Jupyter notebook
├── README.md                       # Project documentation
└── outputs/
    ├── decision_boundary.png       # Decision boundary plots
    ├── confusion_matrices.png      # Confusion matrix comparison
    └── roc_curves.png              # ROC curve plots


---

## Dataset

| Property | Details |
|----------|---------|
| Name | Iris Dataset |
| Source | `sklearn.datasets.load_iris()` |
| Samples | 150 |
| Features | 4 (sepal length, sepal width, petal length, petal width) |
| Classes | 3 (Setosa, Versicolor, Virginica) |
| Missing Values | None |
| Class Balance | Perfectly balanced (50 samples each) |



## Tools & Libraries

| Library | Purpose |
|---------|---------|
| `scikit-learn` | SVM model, metrics, preprocessing |
| `pandas` | Data manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting & visualisation |
| `seaborn` | Statistical visualisation |



##  How to Run

### 1. Clone the repository

git clone https://github.com/yourusername/ML-Tasks.git
cd ML-Tasks/Task2_SVM


### 2. Install dependencies

pip install numpy pandas matplotlib seaborn scikit-learn jupyter


### 3. Launch Jupyter

jupyter notebook SVM_Iris_Classification.ipynb


### 4. Run all cells
Go to **Kernel → Restart & Run All**



##  Methodology

### Step 1 — Data Loading & Exploration
- Loaded Iris dataset directly from `sklearn.datasets`
- Explored shape, class distribution, nulls, and basic statistics
- Generated pair plots to understand feature relationships

### Step 2 — Feature Preparation
- Applied `StandardScaler` to normalise all 4 features
- Used an 80/20 stratified train/test split
- For decision boundary plots, used 2 features: **petal length** and **petal width** (best visual separation)

### Step 3 — Model Training
Trained two SVM variants:

| Model | Kernel | C | Gamma |
|-------|--------|---|-------|
| SVM Linear | `linear` | 1.0 | — |
| SVM RBF | `rbf` | 1.0 | `scale` |

### Step 4 — Evaluation
- Confusion matrices for both kernels
- ROC curves (One-vs-Rest) for all 3 classes
- 5-fold cross-validation accuracy
- Full classification report per class



## Results

| Metric | Linear | RBF |
|--------|--------|-----|
| Accuracy | 96.67% | 96.67% |
| Precision | 96.67% | 96.67% |
| Recall | 96.67% | 96.67% |
| F1-Score | 96.67% | 96.67% |
| AUC | ~0.997 | ~0.997 |
| CV Accuracy (5-fold) | ~96.7% | ~97.5% |

> **Key finding:** Both kernels perform excellently on Iris. RBF edges ahead slightly on cross-validation due to its ability to model the non-linear boundary between Versicolor and Virginica.

---

##  Visualisations

### Decision Boundary
The 2D decision boundary (petal length vs petal width) clearly shows:
- **Linear kernel** — straight hyperplane separating the classes
- **RBF kernel** — curved boundary that better fits the Versicolor/Virginica overlap region

### ROC Curves
All three classes achieve AUC close to **1.0**, confirming excellent model discrimination.

### Confusion Matrix
Setosa is perfectly classified by both kernels. The only misclassifications occur between Versicolor and Virginica, which partially overlap in feature space.

---

##  Key Takeaways

- SVMs are highly effective on small, clean, well-scaled datasets like Iris
- Feature scaling (`StandardScaler`) is essential before training an SVM
- The **RBF kernel** is generally more flexible for non-linearly separable data
- The **Linear kernel** is faster and more interpretable — a good baseline
- Petal features (length & width) are far more discriminative than sepal features

