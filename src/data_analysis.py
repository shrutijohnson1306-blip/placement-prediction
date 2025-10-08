import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

# ==============================
# Setup
# ==============================
# Make sure figures/ folder exists
Path("figures").mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv("data/Placement_data_full_class.csv")

# ==============================
# Basic Info
# ==============================
print("Shape of dataset:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nInfo about columns:")
print(df.info())

print("\nSummary statistics:")
print(df.describe())

# Target distribution
if "status" in df.columns:
    print("\nTarget distribution:")
    print(df["status"].value_counts())

# ==============================
# NumPy Examples
# ==============================
print("\nNumPy stats for ssc_p (10th percentage):")
print("Mean:", np.mean(df["ssc_p"]))
print("Median:", np.median(df["ssc_p"]))
print("Std Dev:", np.std(df["ssc_p"]))

print("\nNumPy stats for degree_p (Degree percentage):")
print("Mean:", np.mean(df["degree_p"]))
print("Median:", np.median(df["degree_p"]))
print("Std Dev:", np.std(df["degree_p"]))

# ==============================
# Visualizations
# ==============================

# Placement status count
sns.countplot(x="status", data=df)
plt.title("Placement Status Count")
plt.savefig("figures/placement_status.png")
plt.clf()

# 10th percentage distribution
sns.histplot(df["ssc_p"], kde=True)
plt.title("10th Percentage Distribution")
plt.savefig("figures/ssc_p_distribution.png")
plt.clf()

# Salary distribution by placement
sns.boxplot(x="status", y="salary", data=df)
plt.title("Salary Distribution by Placement")
plt.savefig("figures/salary_boxplot.png")
plt.clf()

# Correlation heatmap (numeric only)
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap (Numeric Columns)")
plt.savefig("figures/correlation_heatmap.png")
plt.clf()

print("\n✅ Analysis complete. Plots saved in 'figures/' folder.")


