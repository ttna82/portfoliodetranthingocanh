"""Cancer Prediction: Decision Tree

Author: TRAN Thi Ngoc Anh
Originally written as a Google Colab notebook.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# Load the dataset
dataset = pd.read_csv("data/CancerPrediction_DTEnsemble.csv")
dataset = dataset.drop(["id", "Unnamed: 32"], axis=1)
dataset['diagnosis'] = dataset['diagnosis'].map({'M': 1, 'B': 0})

features = dataset.drop(["diagnosis"], axis=1)
X = np.array(features)
y = np.array(dataset["diagnosis"])

# 80/20 Split
X_train, X_val, y_train, y_val = train_test_split(X, y, random_state=0, test_size=0.20)

# --- 1. FULL TREE  ---
tree_full = DecisionTreeClassifier(random_state=0)
tree_full.fit(X_train, y_train)
print(f"Full Tree - Train: {tree_full.score(X_train, y_train):.4f}, Val: {tree_full.score(X_val, y_val):.4f}")

# Visualize FULL tree (no max_depth limit)
plt.figure(figsize=(25, 15))  # Increased size for large tree
plot_tree(tree_full, feature_names=features.columns, class_names=["Benign", "Malignant"], filled=True, rounded=True)
plt.title("Full Decision Tree")
plt.savefig("full_tree.png")

# --- 2. INDIVIDUAL PARAMETER TUNING ---
def sweep_parameter(param_name, values):
    train_accs = []
    val_accs = []
    for val in values:
        kwargs = {param_name: val, "random_state": 0}
        model = DecisionTreeClassifier(**kwargs).fit(X_train, y_train)
        train_accs.append(model.score(X_train, y_train))
        val_accs.append(model.score(X_val, y_val))
    return train_accs, val_accs

# Parameter 1: max_depth
depths = range(1, 21)
t_depth, v_depth = sweep_parameter("max_depth", depths)
plt.figure(figsize=(8, 5))
plt.plot(depths, t_depth, label="Train", marker='o')
plt.plot(depths, v_depth, label="Val", marker='o')
plt.title("Impact of max_depth")
plt.xlabel("Depth")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("sweep_max_depth.png")

# Parameter 2: min_samples_split
splits = range(2, 51, 4)
t_split, v_split = sweep_parameter("min_samples_split", splits)
plt.figure(figsize=(8, 5))
plt.plot(splits, t_split, label="Train", marker='o')
plt.plot(splits, v_split, label="Val", marker='o')
plt.title("Impact of min_samples_split")
plt.xlabel("Min Samples Split")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("sweep_min_samples_split.png")

# Parameter 3: min_samples_leaf
leaves = range(1, 51, 4)
t_leaf, v_leaf = sweep_parameter("min_samples_leaf", leaves)
plt.figure(figsize=(8, 5))
plt.plot(leaves, t_leaf, label="Train", marker='o')
plt.plot(leaves, v_leaf, label="Val", marker='o')
plt.title("Impact of min_samples_leaf")
plt.xlabel("Min Samples Leaf")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("sweep_min_samples_leaf.png")

# Parameter 4: criterion
crit_vals = ["gini", "entropy", "log_loss"]
t_crit, v_crit = sweep_parameter("criterion", crit_vals)
plt.figure(figsize=(8, 5))
x = np.arange(len(crit_vals))
plt.bar(x - 0.2, t_crit, 0.4, label='Train', color='skyblue')
plt.bar(x + 0.2, v_crit, 0.4, label='Val', color='orange')
plt.xticks(x, crit_vals)
plt.title("Impact of criterion")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("sweep_criterion.png")

# Parameter 5: splitter
splitters = ["best", "random"]
t_splitr, v_splitr = sweep_parameter("splitter", splitters)
plt.figure(figsize=(8, 5))
x = np.arange(len(splitters))
plt.bar(x - 0.2, t_splitr, 0.4, label='Train', color='skyblue')
plt.bar(x + 0.2, v_splitr, 0.4, label='Val', color='orange')
plt.xticks(x, splitters)
plt.title("Impact of splitter")
plt.ylabel("Accuracy")
plt.legend()
plt.savefig("sweep_splitter.png")

# --- 3. REGULARIZED TREE ---
tree_reg = DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=20,
    min_samples_leaf=10,
    criterion="entropy",
    splitter="best",
    random_state=0
)
tree_reg.fit(X_train, y_train)
print(f"Regularized Tree - Train: {tree_reg.score(X_train, y_train):.4f}, Val: {tree_reg.score(X_val, y_val):.4f}")

plt.figure(figsize=(15, 8))
plot_tree(tree_reg, feature_names=features.columns, class_names=["Benign", "Malignant"], filled=True)
plt.title("Regularized Tree Visualization")
plt.savefig("regularized_tree.png")

# --- 4. FEATURE IMPORTANCE ---
importance_df = pd.DataFrame({
    "Feature": features.columns,
    "Importance": tree_reg.feature_importances_
}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x="Importance", y="Feature", data=importance_df.head(5))
plt.title("Top 5 Feature Importances")
plt.savefig("feature_importance.png")

# --- 5. GRID SEARCH ---
# Define the parameter grid
param_grid = {
    'max_depth': [3, 5, 10, None],
    'min_samples_split': [2, 10, 20],
    'min_samples_leaf': [1, 5, 10, 20],
    'criterion': ['gini', 'entropy', 'log_loss'],
    'splitter': ['best', 'random']
}

# Perform Grid Search
grid_search = GridSearchCV(
    estimator=DecisionTreeClassifier(random_state=0),
    param_grid=param_grid,
    cv=3,                 # 3-fold cross-validation
    scoring='accuracy',
    return_train_score=True
)
grid_search.fit(X_train, y_train)

# Convert results to a DataFrame for analysis
results = pd.DataFrame(grid_search.cv_results_)

# Pivot the data for the heatmap
# Since there are 5 parameters, the heatmap will show the AVERAGE
# accuracy for each (max_depth, min_samples_leaf) pair across all other settings.
heatmap_data = results.pivot_table(
    index='param_max_depth',
    columns='param_min_samples_leaf',
    values='mean_test_score'
)

# Plot the heatmap
plt.figure(figsize=(10, 7))
sns.heatmap(heatmap_data, annot=True, fmt=".3f", cmap="YlGnBu")
plt.title("Grid Search: Accuracy Landscape (Depth vs Leaf)")
plt.xlabel("min_samples_leaf")
plt.ylabel("max_depth")
plt.savefig("grid_search_heatmap.png")

# Print the definitive "Winner"
print("\n--- Optimized Model Results ---")
print("Best Parameters Found:", grid_search.best_params_)
print(f"Best Cross-Validation Score: {grid_search.best_score_:.4f}")

# --- 6. DECISION BOUNDARY ---
idx1, idx2 = 0, 1 # radius_mean, texture_mean
X_vis = X_train[:, [idx1, idx2]]
tree_vis = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_vis, y_train)
x_min, x_max = X_vis[:, 0].min() - 1, X_vis[:, 0].max() + 1
y_min, y_max = X_vis[:, 1].min() - 1, X_vis[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))
Z = tree_vis.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
plt.figure(figsize=(8,6))
plt.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
plt.scatter(X_vis[:, 0], X_vis[:, 1], c=y_train, edgecolors='k', cmap='RdYlBu')
plt.xlabel(features.columns[idx1])
plt.ylabel(features.columns[idx2])
plt.title("Decision Boundary (2 Features)")
plt.savefig("decision_boundary.png")

# --- 7. CROSS-VALIDATION ---
# Perform 5-fold cross-validation for the Decision Tree
cv_scores = cross_val_score(
    estimator=DecisionTreeClassifier(random_state=0),
    X=X_train,
    y=y_train,
    cv=5,
    scoring='accuracy'
)

# Print CV scores
print("Cross-Validation Scores:", cv_scores)
print("Mean CV Score:", cv_scores.mean())
print("Standard Deviation of CV Scores:", cv_scores.std())

# Visualization: Line plot of CV scores
plt.figure(figsize=(8, 5))
plt.plot(np.arange(1, len(cv_scores) + 1), cv_scores, marker='o', label="CV Accuracy")
plt.axhline(y=cv_scores.mean(), color='r', linestyle='--', label="Mean Accuracy")
plt.title("Cross-Validation Scores Across Folds")
plt.xlabel("Fold Number")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.savefig("cv_scores_plot.png")