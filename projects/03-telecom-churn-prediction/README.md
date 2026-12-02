# 📞 Telecom Churn Prediction

*Group project · Finance*

**Business problem.** A telecom operator loses 14.6% of its customers each year, and keeping a customer costs 5 to 25× less than winning a new one. Can we spot churners early, and does the method transfer to credit default scoring?

**Approach.** 3,333 customers. Mann-Whitney tests, SMOTE for class imbalance, 4 models (LR, DT, RF, GBM), stratified 5-fold CV, F1-optimal threshold of 0.56 and SHAP for explainability.

**Tools.** Python, scikit-learn, Random Forest, SMOTE, SHAP, Google Colab

**Key findings**

- Random Forest: AUC 0.916, accuracy 94%, recall 81% on churners
- Churners make 51.8% more customer-service calls
- International-plan customers churn at 4× the baseline rate

**Original project:** [Finance Group Project.pdf](<./Finance Group Project.pdf>)

**▶ Try the model:** [live demo](https://ttna82.github.io/portfoliodetranthingocanh/projects/03-telecom-churn-prediction/demo/), running in your browser. The exported model and the page are in [`demo/`](demo/).

## Code

> **✅ Dataset included** in this project's `data/` folder:
>
> - `data/churn-bigml-80.csv`
> - `data/churn-bigml-20.csv`


[`code/churn_prediction.py`](code/churn_prediction.py): the full pipeline, from descriptive statistics and Mann-Whitney / chi² tests to SMOTE, four models (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting), stratified 5-fold cross-validation, ROC curves, SHAP and a critical discussion.

**How to run**

```bash
pip install pandas numpy scikit-learn imbalanced-learn shap matplotlib seaborn scipy ipython
python code/churn_prediction.py
```

Run from the project folder. On Colab the script asks you to upload the two CSV files if they are missing. Figures and tables are saved to `outputs/`.

[← Back to the portfolio deck](https://ttna82.github.io/portfoliodetranthingocanh/#churn)
