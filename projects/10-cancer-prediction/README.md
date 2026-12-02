# 🩺 Cancer Prediction

*Machine learning · notebook*

**Business problem.** Classify tumours as benign or malignant from cell measurements, with a model people can read.

**Approach.** Decision tree with an 80/20 split. Full vs regularised tree, sweeps of 5 hyperparameters, GridSearchCV, 5-fold cross-validation and feature importance.

**Tools.** Python, scikit-learn, Decision Tree, GridSearchCV, pandas, seaborn

**Key findings**

- The full tree overfits: 100% train, 91.2% validation
- The regularised tree reaches 94.7% validation accuracy
- “Concave points (worst)” is by far the strongest feature

**Original project:** [TRAN Thi Ngoc Anh_Cancer_Prediction.ipynb](<./TRAN Thi Ngoc Anh_Cancer_Prediction.ipynb>)

**▶ Try the model:** [live demo](https://ttna82.github.io/portfoliodetranthingocanh/projects/10-cancer-prediction/demo/), running in your browser. The exported model and the page are in [`demo/`](demo/).

## Code

> **✅ Dataset included** in this project's `data/` folder:
>
> - `data/CancerPrediction_DTEnsemble.csv`


Three scripts on the same breast-cancer dataset (`CancerPrediction_DTEnsemble.csv`, the Wisconsin diagnostic data with 30 cell measurements):

- [`code/decision_tree.py`](code/decision_tree.py): full vs regularised tree, sweeps of 5 hyperparameters, grid search heatmap, decision boundary and 5-fold cross-validation.
- [`code/bagging.py`](code/bagging.py): bagging with logistic regression and with decision trees, each tuned by grid search and compared with a single tree.
- [`code/boosting.py`](code/boosting.py): AdaBoost with an overfitting check, an `n_estimators` × `learning_rate` grid search, the top 10 features and an interactive prediction for a new patient.

**How to run**

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python code/decision_tree.py   # likewise bagging.py, boosting.py
```

Run from the project folder. The last step of `boosting.py` asks for input in the terminal.

[← Back to the portfolio deck](https://ttna82.github.io/portfoliodetranthingocanh/#cancer)
