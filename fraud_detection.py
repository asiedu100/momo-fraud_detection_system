# -*- coding: utf-8 -*-
"""
Fraud Detection in Mobile Money Transactions
Step 1: Load Data & Exploratory Data Analysis (EDA)
Dataset: PaySim (from Kaggle)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------
# 1. Load the dataset
# ------------------------------
# Adjust the filename if yours is different
file_name = "PS_20174392719_1491204439457_log.csv"
df = pd.read_csv(file_name)

print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# ------------------------------
# 2. Basic info and statistics
# ------------------------------
print("\nDataset Info:")
print(df.info())

print("\nSummary statistics for numerical columns:")
print(df.describe())

print("\nMissing values per column:")
print(df.isnull().sum())

# ------------------------------
# 3. Target variable analysis
# ------------------------------
print("\nClass distribution (isFraud):")
print(df['isFraud'].value_counts())
print(f"Fraud percentage: {df['isFraud'].mean()*100:.4f}%")

print("\nClass distribution (isFlaggedFraud):")
print(df['isFlaggedFraud'].value_counts())

# ------------------------------
# 4. Investigate the target leakage warning
# ------------------------------
# Compare balance columns for fraud vs non-fraud transactions
fraud = df[df['isFraud'] == 1]
non_fraud = df[df['isFraud'] == 0]

print("\n--- Balance columns for FRAUD transactions ---")
print(fraud[['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']].describe())

print("\n--- Balance columns for NON-FRAUD transactions ---")
print(non_fraud[['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']].describe())

# Visual check: plot distributions (optional, but helpful)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
cols = ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
for i, col in enumerate(cols):
    ax = axes[i//2, i%2]
    ax.hist([fraud[col], non_fraud[col]], bins=50, label=['Fraud', 'Non-Fraud'], alpha=0.7, log=True)
    ax.set_title(col)
    ax.legend()
plt.tight_layout()
plt.show()

# ------------------------------
# 5. Drop the leaking columns (as per dataset warning)
# ------------------------------
# Also drop columns that are identifiers (nameOrig, nameDest) because they are high cardinality
# and not useful for generalization. We'll keep step, type, amount, and the fraud flags.
cols_to_drop = ['oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest',
                'nameOrig', 'nameDest', 'isFlaggedFraud']  # isFlaggedFraud is also a rule, not a feature
df_clean = df.drop(columns=cols_to_drop)

print("\nRemaining columns after dropping leaky and ID columns:")
print(df_clean.columns.tolist())

# ------------------------------
# 6. Save cleaned data (optional)
# ------------------------------
# df_clean.to_csv('paysim_cleaned.csv', index=False)
# print("\nCleaned data saved to 'paysim_cleaned.csv'")

print("\n✅ Step 1 complete! Now we have a clean dataset ready for feature engineering.")