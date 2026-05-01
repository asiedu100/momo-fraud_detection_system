# -*- coding: utf-8 -*-
"""
Fraud Detection in Mobile Money Transactions
Step 2: Feature Engineering & Decision Tree Model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, precision_recall_curve, auc)
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# ------------------------------
# 1. Load the cleaned data (from previous step)
# ------------------------------
# If you saved the cleaned CSV, load it. Otherwise, use the original and drop columns again.
file_name = "PS_20174392719_1491204439457_log.csv"
df = pd.read_csv(file_name)

# Drop the same columns as before
cols_to_drop = ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest',
                'nameOrig', 'nameDest', 'isFlaggedFraud']
df_clean = df.drop(columns=cols_to_drop)

print("Dataset shape after dropping leaky columns:", df_clean.shape)
print("\nFirst 5 rows:")
print(df_clean.head())

# ------------------------------
# 2. Feature Engineering
# ------------------------------
# Create time-based features from 'step' (1 step = 1 hour)
df_clean['hour'] = df_clean['step'] % 24                    # Hour of day (0-23)
df_clean['day_of_week'] = (df_clean['step'] // 24) % 7      # Day of week (0-6)
df_clean['weekend'] = df_clean['day_of_week'].isin([5,6]).astype(int)  # Weekend flag

# Log transform 'amount' to reduce skewness (add 1 to avoid log(0))
df_clean['log_amount'] = np.log1p(df_clean['amount'])

# Bin 'amount' into categories (optional, can be used instead of raw amount)
df_clean['amount_bin'] = pd.cut(df_clean['amount'],
                                 bins=[0, 100, 1000, 10000, 100000, 1e7],
                                 labels=['tiny', 'small', 'medium', 'large', 'huge'])

print("\nNew features added. Columns now:")
print(df_clean.columns.tolist())
print(df_clean[['hour', 'day_of_week', 'weekend', 'log_amount', 'amount_bin']].head())

# ------------------------------
# 3. Prepare features (X) and target (y)
# ------------------------------
# Define which columns to use as features
# We'll use: type, amount (or log_amount), hour, day_of_week, weekend
# You can experiment with amount vs log_amount vs amount_bin
feature_cols = ['type', 'log_amount', 'hour', 'day_of_week', 'weekend']
X = df_clean[feature_cols].copy()
y = df_clean['isFraud']

print("\nFeature matrix shape:", X.shape)
print("Target distribution:\n", y.value_counts())

# ------------------------------
# 4. Train-test split (stratified to preserve class imbalance)
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")
print(f"Fraud % in training: {y_train.mean()*100:.4f}%")
print(f"Fraud % in test: {y_test.mean()*100:.4f}%")

# ------------------------------
# 5. Create preprocessing pipeline
# ------------------------------
# We need to one-hot encode the 'type' column (categorical)
# Numeric features can be kept as-is (trees don't need scaling)
categorical_features = ['type']
numeric_features = ['log_amount', 'hour', 'day_of_week', 'weekend']  # all numeric

# Create transformers
categorical_transformer = OneHotEncoder(handle_unknown='ignore')
numeric_transformer = 'passthrough'  # no transformation needed

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', categorical_transformer, categorical_features),
        ('num', numeric_transformer, numeric_features)
    ])

# ------------------------------
# 6. Build the Decision Tree model with class weights
# ------------------------------
# Using class_weight='balanced' automatically adjusts weights inversely proportional to class frequencies
dt_model = DecisionTreeClassifier(
    class_weight='balanced',
    random_state=42,
    max_depth=10,           # limit depth to avoid overfitting
    min_samples_split=20,    # minimum samples to split a node
    min_samples_leaf=10      # minimum samples in a leaf
)

# Create a pipeline that first preprocesses, then fits the model
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', dt_model)
])

# Train the model
print("\nTraining Decision Tree...")
pipeline.fit(X_train, y_train)

# ------------------------------
# 7. Evaluate on test set
# ------------------------------
y_pred = pipeline.predict(X_test)
y_pred_proba = pipeline.predict_proba(X_test)[:, 1]  # probability of fraud

print("\n" + "="*50)
print("CLASSIFICATION REPORT")
print("="*50)
print(classification_report(y_test, y_pred, target_names=['Not Fraud', 'Fraud']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Fraud', 'Fraud'],
            yticklabels=['Not Fraud', 'Fraud'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')
plt.show()

# ROC-AUC and Precision-Recall AUC
roc_auc = roc_auc_score(y_test, y_pred_proba)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
pr_auc = auc(recall, precision)

print(f"\nROC-AUC Score: {roc_auc:.4f}")
print(f"Precision-Recall AUC: {pr_auc:.4f}")

# Plot Precision-Recall curve
plt.figure(figsize=(8,6))
plt.plot(recall, precision, marker='.', label=f'PR-AUC = {pr_auc:.4f}')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()
plt.grid(True)
plt.show()

# ------------------------------
# 8. Feature Importance
# ------------------------------
# Get feature names after one-hot encoding
feature_names = (pipeline.named_steps['preprocessor']
                 .named_transformers_['cat']
                 .get_feature_names_out(categorical_features).tolist())
feature_names.extend(numeric_features)

importances = pipeline.named_steps['classifier'].feature_importances_

# Sort and plot
indices = np.argsort(importances)[::-1]
plt.figure(figsize=(10,6))
plt.title('Feature Importances')
plt.bar(range(len(importances)), importances[indices], align='center')
plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45, ha='right')
plt.tight_layout()
plt.show()

print("\n✅ Step 2 complete! Model trained and evaluated.")


# ------------------------------
# 10. Test on new transactions
# ------------------------------
def predict_transaction(transaction_type, amount, step, model_pipeline):
    """
    Predict whether a single transaction is fraudulent.

    Parameters:
    transaction_type: str - one of 'PAYMENT', 'TRANSFER', 'CASH_OUT', 'CASH_IN', 'DEBIT'
    amount: float - transaction amount
    step: int - time step (hour)
    model_pipeline: trained pipeline object

    Returns:
    prediction and probability
    """
    # Create a DataFrame with the transaction
    new = pd.DataFrame({
        'type': [transaction_type],
        'amount': [amount],
        'step': [step]
    })

    # Apply the same feature engineering as during training
    new['log_amount'] = np.log1p(new['amount'])
    new['hour'] = new['step'] % 24
    new['day_of_week'] = (new['step'] // 24) % 7
    new['weekend'] = new['day_of_week'].isin([5, 6]).astype(int)

    # Keep only the features the model expects
    X_new = new[['type', 'log_amount', 'hour', 'day_of_week', 'weekend']]

    # Predict
    pred = model_pipeline.predict(X_new)[0]
    prob = model_pipeline.predict_proba(X_new)[0, 1]

    return pred, prob


# Test with a few examples
test_cases = [
    ('TRANSFER', 575755765867565, 8),  # large transfer at hour 100
    ('PAYMENT', 78786878676, 7),  # small payment at hour 50
    ('CASH_OUT', 876655443, 9),  # cash-out at hour 10
    ('TRANSFER', 654, 0),  # very large transfer
]

print("\n" + "=" * 50)
print("TESTING ON NEW TRANSACTIONS")
print("=" * 50)

for t_type, amt, st in test_cases:
    pred, prob = predict_transaction(t_type, amt, st, pipeline)
    result = "FRAUD" if pred == 1 else "LEGIT"
    print(f"Type: {t_type:8} | Amount: {amt:8,.0f} | Step: {st:3} --> {result} (fraud prob: {prob:.2f})")

# ------------------------------
# 9. (Optional) Visualize a small part of the tree
# ------------------------------
# Since the tree is large, we'll limit depth for visualization
small_tree = DecisionTreeClassifier(max_depth=3, class_weight='balanced', random_state=42)
small_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', small_tree)
])
small_pipeline.fit(X_train, y_train)

plt.figure(figsize=(20,10))
plot_tree(small_pipeline.named_steps['classifier'],
          feature_names=feature_names,
          class_names=['Not Fraud', 'Fraud'],
          filled=True, rounded=True, fontsize=10)
plt.show()