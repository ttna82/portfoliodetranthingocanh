"""Cancer Prediction: AdaBoost

Author: TRAN Thi Ngoc Anh
Originally written as a Google Colab notebook.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# --- 1. Load and Preprocess Data ---
# Load the cancer dataset
dataset = pd.read_csv("data/CancerPrediction_DTEnsemble.csv")

# Clean unnecessary columns
dataset = dataset.drop(["id", "Unnamed: 32"], axis=1, errors='ignore')

# Encode Target: Malignant (M) -> 1, Benign (B) -> 0
dataset['diagnosis'] = dataset['diagnosis'].map({'M': 1, 'B': 0})

# Separate features and target
features = dataset.drop(["diagnosis"], axis=1)
X = np.array(features)
y = np.array(dataset["diagnosis"])

# Split into Training (80%) and Validation (20%)
X_train, X_val, y_train, y_val = train_test_split(X, y, random_state=0, test_size=0.20)

# --- 2. Baseline Model & Overfitting Check ---
# Train initial AdaBoost Classifier
adaboost = AdaBoostClassifier(n_estimators=50, random_state=0)
adaboost.fit(X_train, y_train)

# Calculate Accuracies
train_pred = adaboost.predict(X_train)
val_pred = adaboost.predict(X_val)

train_acc = accuracy_score(y_train, train_pred)
val_acc = accuracy_score(y_val, val_pred)

print(f"Baseline Training Accuracy:   {train_acc:.4f}")
print(f"Baseline Validation Accuracy: {val_acc:.4f}")

# --- DETECT OVERFITTING/ UNDERFITTING ---
# Threshold: If training is perfect (1.0) but validation is lower, it's classic overfitting.
if train_acc == 1.0 and val_acc < 1.0:
    print("\n>> DIAGNOSIS: OVERFITTING DETECTED.")
    print(f"   The model has memorized the training data perfectly (100%),")
    print(f"   but the Validation score is lower ({val_acc:.4f}).")
    print("   This 'gap' means the model is not generalizing perfectly to new data.")

elif train_acc > val_acc + 0.05:
    print("\n>> DIAGNOSIS: OVERFITTING DETECTED (High Variance).")
    print("   There is a significant gap (>5%) between Training and Validation.")

elif train_acc < 0.90:
    print(">> Status: UNDERFITTING. (Increase n_estimators or max_depth)")

else:
    print("\n>> DIAGNOSIS: Balanced Model.")

# --- 3. Manual Tuning: Varying n_estimators ---
n_estimators_range = range(10, 210, 10)
train_scores = []
val_scores = []

for n in n_estimators_range:
    model = AdaBoostClassifier(n_estimators=n, random_state=0)
    model.fit(X_train, y_train)
    train_scores.append(model.score(X_train, y_train))
    val_scores.append(model.score(X_val, y_val))

# Plot the tuning curve
plt.figure(figsize=(8, 5))
plt.plot(n_estimators_range, train_scores, label="Training Accuracy", marker='o')
plt.plot(n_estimators_range, val_scores, label="Validation Accuracy", marker='o')
plt.xlabel("Number of Estimators")
plt.ylabel("Accuracy")
plt.title("Effect of n_estimators on AdaBoost Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# --- 4. Grid Search & Heatmap ---
# We tune 'n_estimators' AND 'learning_rate' to create a 2D heatmap
param_grid = {
    'n_estimators': [50, 100, 150, 200],
    'learning_rate': [0.01, 0.1, 1.0]
}

grid_search = GridSearchCV(AdaBoostClassifier(random_state=0), param_grid, cv=5)
grid_search.fit(X_train, y_train)

print(f"\nBest Parameters from Grid Search: {grid_search.best_params_}")
print(f"Best CV Accuracy: {grid_search.best_score_:.4f}")

# Create Heatmap
results = pd.DataFrame(grid_search.cv_results_)
heatmap_data = results.pivot_table(index='param_learning_rate', columns='param_n_estimators', values='mean_test_score')

plt.figure(figsize=(8, 6))
sns.heatmap(heatmap_data, annot=True, cmap='YlGnBu', fmt='.3f')
plt.title("Grid Search Heatmap: Learning Rate vs n_estimators")
plt.show()

# --- 5. Top 10 Features ---
best_model = grid_search.best_estimator_
importances = best_model.feature_importances_
indices = np.argsort(importances)[::-1][:10] # Top 10 indices

plt.figure(figsize=(10, 6))
plt.title("Top 10 Feature Importances (AdaBoost)")
plt.barh(range(10), importances[indices], align="center", color="orange")
plt.yticks(range(10), features.columns[indices])
plt.gca().invert_yaxis()
plt.show()

# --- 6. New Patient Prediction ---
def predict_new_patient():
    """
    Simulates inputting a new patient based on the Cancer Dataset columns.
    Since there are 30 columns, we will ask for the Top 10 and fill the rest with averages
    for demonstration purposes.
    """
print("\n--- New Patient Prediction ---")
print("Please enter values for the top 10 key features:")

# --- 6. New Patient Prediction (Interactive Mode) ---
def predict_new_patient_interactive():
    print("\n--- New Patient Prediction (Manual Input) ---")

    # 1. Retrieve Model & Top Features
    if 'best_model' not in globals():
        print("Error: 'best_model' not found. Please run the Grid Search section first.")
        return

    # Calculate Top 10 features dynamically
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1][:10]
    top_10_cols = features.columns[indices][:10]

    # 2. Create Base Patient (Average values)
    # We start with averages so that features we DON'T ask for have neutral values
    new_patient = features.mean().values.reshape(1, -1)

    print(f"Please enter values for the top {len(top_10_cols)} features.\n")

    # 3. Input Loop
    try:
        for col_name in top_10_cols:
            # This creates the input box
            val_str = input(f"Enter value for '{col_name}': ")

            # Convert text to number
            val = float(val_str)

            # Update the specific column in our patient row
            col_idx = features.columns.get_loc(col_name)
            new_patient[0, col_idx] = val

        # 4. Predict
        prediction = best_model.predict(new_patient)[0]

        print("\n-----------------------------")
        if prediction == 1:
            print(">>> Result: MALIGNANT (High Risk)")
        else:
            print(">>> Result: BENIGN (Low Risk)")
        print("-----------------------------")

    except ValueError:
        print("\n[!] Error: You entered text instead of a number. Please try again.")
    except KeyboardInterrupt:
        print("\n[!] Input stopped by user.")

# Run the interactive function
predict_new_patient_interactive()