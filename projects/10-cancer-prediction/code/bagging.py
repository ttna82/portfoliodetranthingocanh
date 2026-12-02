"""Cancer Prediction: Bagging (Logistic Regression and Decision Tree)

Author: TRAN Thi Ngoc Anh
Originally written as a Google Colab notebook.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler

# 1. Load and Preprocess the Dataset
dataset = pd.read_csv("data/CancerPrediction_DTEnsemble.csv")

# Data Cleaning
dataset = dataset.drop(["id", "Unnamed: 32"], axis=1, errors='ignore')

# Encode diagnosis: Malignant (M) = 1, Benign (B) = 0
dataset['diagnosis'] = dataset['diagnosis'].map({'M': 1, 'B': 0})

# Define features and target
X = dataset.drop(["diagnosis"], axis=1)
y = dataset["diagnosis"]

# Scale the data (Important for Logistic Regression convergence)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=400
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}\n")

# --- 2. Check for Overfitting (Baseline Decision Tree) ---

# Fit a standard unpruned Decision Tree
dt_baseline = DecisionTreeClassifier(random_state=400)
dt_baseline.fit(X_train, y_train)

# Calculate scores
train_score = dt_baseline.score(X_train, y_train)
test_score = dt_baseline.score(X_test, y_test)

print(f"Baseline Tree Train Accuracy: {train_score:.4f}")
print(f"Baseline Tree Test Accuracy:  {test_score:.4f}")

max_depth = dt_baseline.get_depth()
print(f"Baseline Tree Max Depth: {max_depth}\n")

if train_score > test_score + 0.05:  # Threshold for "significant" difference
    print(">> Observation: The model is OVERFITTING (High Train score, lower Test score).\n")
else:
    print(">> Observation: The model is well-balanced.\n")

# --- 3. Grid Search: Bagging with Logistic Regression ---

# Base Estimator: Logistic Regression
lr_base = LogisticRegression(random_state=400, max_iter=2000)

# Bagging Wrapper
bag_lr = BaggingClassifier(estimator=lr_base, random_state=400)

# Parameter Grid (tuning n_estimators)
param_grid_lr = {
    'n_estimators': [10, 20, 50, 100]
}

# Perform Grid Search
grid_lr = GridSearchCV(bag_lr, param_grid_lr, cv=5, scoring='accuracy', n_jobs=-1)
grid_lr.fit(X_train, y_train)

# Results
print(f"Best Parameters (LR Bagging): {grid_lr.best_params_}")
print(f"Best CV Accuracy: {grid_lr.best_score_:.4f}")

# Final Evaluation
best_lr = grid_lr.best_estimator_
pred_lr = best_lr.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test, pred_lr):.4f}")
print(f"AUC Score: {roc_auc_score(y_test, pred_lr):.4f}\n")

# --- 4. Bagging (Decision Tree): Individual parameter tuning ---

def sweep_bagging_parameter(param_name, values, fixed_n_estimators=50):
    """
    Sweeps parameters for a Bagging model.
    - If param_name is 'n_estimators', it tunes the Bagging wrapper.
    - If param_name is anything else (depth, split, etc.), it tunes the internal Decision Tree.
    """
    train_accs = []
    val_accs = []

    for val in values:
        if param_name == 'n_estimators':
            model = BaggingClassifier(
                estimator=DecisionTreeClassifier(random_state=0),
                n_estimators=val,
                random_state=0
            )
        else:
            base_tree = DecisionTreeClassifier(**{param_name: val}, random_state=0)
            model = BaggingClassifier(
                estimator=base_tree,
                n_estimators=fixed_n_estimators,
                random_state=0
            )

        model.fit(X_train, y_train)
        train_accs.append(model.score(X_train, y_train))
        val_accs.append(model.score(X_val, y_val))

    return train_accs, val_accs

import matplotlib.pyplot as plt

# Tuning n_estimators (How many trees?)
# Temporarily split X_train and y_train to create a validation set for this cell
from sklearn.model_selection import train_test_split
X_train_split, X_val, y_train_split, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=400)

estimators_range = [10, 20, 50, 100, 150]
t_est, v_est = sweep_bagging_parameter("n_estimators", estimators_range)

plt.figure(figsize=(8, 5))
plt.plot(estimators_range, t_est, label="Train", marker='o')
plt.plot(estimators_range, v_est, label="Val", marker='o')
plt.title("Bagging: Impact of n_estimators")
plt.xlabel("Number of Trees")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("bagging_n_estimators.png")
plt.show()

# Tuning max_depth (of the inner trees)
# Note: In Bagging, deeper trees are often allowed because averaging reduces overfitting.
depths = range(1, 21)
t_depth, v_depth = sweep_bagging_parameter("max_depth", depths, fixed_n_estimators=50)

plt.figure(figsize=(8, 5))
plt.plot(depths, t_depth, label="Train", marker='o')
plt.plot(depths, v_depth, label="Val", marker='o')
plt.title("Bagging: Impact of max_depth (Inner Tree)")
plt.xlabel("Depth")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("bagging_max_depth.png")
plt.show()

# Tuning min_samples_split
splits = range(2, 51, 4)
t_split, v_split = sweep_bagging_parameter("min_samples_split", splits, fixed_n_estimators=50)

plt.figure(figsize=(8, 5))
plt.plot(splits, t_split, label="Train", marker='o')
plt.plot(splits, v_split, label="Val", marker='o')
plt.title("Bagging: Impact of min_samples_split")
plt.xlabel("Min Samples Split")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("bagging_min_samples_split.png")
plt.show()

# Tuning min_samples_leaf
leaves = range(1, 51, 4)
t_leaf, v_leaf = sweep_bagging_parameter("min_samples_leaf", leaves, fixed_n_estimators=50)

plt.figure(figsize=(8, 5))
plt.plot(leaves, t_leaf, label="Train", marker='o')
plt.plot(leaves, v_leaf, label="Val", marker='o')
plt.title("Bagging: Impact of min_samples_leaf")
plt.xlabel("Min Samples Leaf")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("bagging_min_samples_leaf.png")
plt.show()

# --- 5. Grid Search: Bagging with Decision Tree ---
print("\n--- Tuning Bagging with Decision Tree ---")

dt_base = DecisionTreeClassifier(random_state=400)
bag_dt = BaggingClassifier(estimator=dt_base, random_state=400)

# Tuning both the Bag size and the Tree structure
param_grid_dt = {
    'n_estimators': [50, 100],
    'estimator__max_depth': [3, 5, 10, None],
    'estimator__min_samples_split': [2, 5, 10],
    'estimator__min_samples_leaf': [1, 2, 4]
}

grid_dt = GridSearchCV(bag_dt, param_grid_dt, cv=5, scoring='accuracy', n_jobs=-1)
grid_dt.fit(X_train, y_train)

# Results
print(f"Best Parameters (DT Bagging): {grid_dt.best_params_}")
print(f"Best CV Accuracy: {grid_dt.best_score_:.4f}\n")

# --- 5a. Heatmap Visualization ---
import seaborn as sns

# Convert results to DataFrame
results_df = pd.DataFrame(grid_dt.cv_results_)

# Pivot data for heatmap (averaging across n_estimators and other params)
# Visualize max_depth vs min_samples_leaf as a representative pair
pivot_table = results_df.pivot_table(
    index='param_estimator__max_depth',
    columns='param_estimator__min_samples_leaf',
    values='mean_test_score'
)

plt.figure(figsize=(10, 6))
sns.heatmap(pivot_table, annot=True, cmap='YlGnBu', fmt='.4f')
plt.title('Grid Search: max_depth vs min_samples_leaf (Accuracy)')
plt.show()

# --- 5b. Top 10 Most Predictive Features ---
# In Bagging with Decision Trees, we average importance across all trees in the best ensemble
best_bagging_model = grid_dt.best_estimator_

# Calculate average feature importance across all estimators in the bag
feature_importances = np.mean([
    tree.feature_importances_ for tree in best_bagging_model.estimators_
], axis=0)

# Create a Series for easy sorting and plotting
feat_importances = pd.Series(feature_importances, index=dataset.drop(["diagnosis"], axis=1).columns)
top_10_features = feat_importances.nlargest(10)



plt.figure(figsize=(10, 6))
top_10_features.sort_values().plot(kind='barh', color='teal')
plt.title('Top 10 Most Predictive Features (Bagging Ensemble)')
plt.xlabel('Average Information Gain (Importance)')
plt.show()

print("Top 10 Features:")
print(top_10_features)

# --- 6. Final Evaluation on Hold-Out Test Set ---
best_model = grid_dt.best_estimator_
pred_test = best_model.predict(X_test)

print("--- Final Model Performance ---")
print(f"Test Set Accuracy: {accuracy_score(y_test, pred_test):.4f}")
print(f"Test Set AUC Score: {roc_auc_score(y_test, pred_test):.4f}")