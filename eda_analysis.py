from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pandas.api.types import is_string_dtype

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "student_performance.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA)
print("=" * 65)
print("EDA - STUDENT PERFORMANCE ANALYSIS")
print("=" * 65)

# 1. Questions before analysis
questions = [
    "Is daily study time associated with students' average scores?",
    "Do students who completed test preparation score higher?",
    "Is attendance associated with academic performance?",
    "Which subject has the highest average score?",
    "Are there missing values, duplicates, or unusual score values?"
]
print("\n1. QUESTIONS TO INVESTIGATE")
for i, q in enumerate(questions, 1):
    print(f"{i}. {q}")

# 2. Explore structure
print("\n2. DATA STRUCTURE")
print("Shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nSample records:\n", df.head())
print("\nUnique values per column:\n", df.nunique())

# 3. Data quality checks
print("\n3. DATA QUALITY")
missing = df.isna().sum()
print("Missing values:\n", missing[missing > 0] if missing.sum() else "None")
print("Duplicate rows:", df.duplicated().sum())
score_cols = ["Math_Score", "Reading_Score", "Writing_Score"]
for col in score_cols:
    invalid = ((df[col] < 0) | (df[col] > 100)).sum()
    print(f"{col}: values outside 0-100 = {invalid}")

# Prepare analysis copy: median for numeric missing values; mode for categorical
clean = df.copy()
for col in clean.select_dtypes(include="number").columns:
    if col != "Student_ID":
        clean[col] = clean[col].fillna(clean[col].median())
for col in clean.columns[clean.dtypes.map(is_string_dtype)]:
    if clean[col].isna().any():
        clean[col] = clean[col].fillna(clean[col].mode()[0])
clean = clean.drop_duplicates()
clean["Average_Score"] = clean[score_cols].mean(axis=1)

# 4. Statistical summaries
print("\n4. DESCRIPTIVE STATISTICS")
print(clean[["Study_Hours_Per_Day","Attendance_Percent"] + score_cols + ["Average_Score"]].describe().round(2))
print("\nAverage score by subject:\n", clean[score_cols].mean().round(2))
print("\nPerformance-level counts:\n", clean["Performance_Level"].value_counts())

# 5. Hypothesis tests
print("\n5. HYPOTHESIS TESTS (significance level = 0.05)")
# H1: Study hours and average score are positively correlated
valid = clean[["Study_Hours_Per_Day","Average_Score"]].dropna()
r, p = stats.pearsonr(valid["Study_Hours_Per_Day"], valid["Average_Score"])
print(f"H1 Pearson correlation (study hours vs average score): r={r:.3f}, p={p:.4g}")
print("Decision:", "Evidence of an association" if p < .05 else "Insufficient evidence of an association")
# H2: test preparation completers score higher than non-completers
a = clean.loc[clean["Test_Preparation"]=="Completed", "Average_Score"]
b = clean.loc[clean["Test_Preparation"]=="Not Completed", "Average_Score"]
t, p2 = stats.ttest_ind(a, b, equal_var=False)
print(f"H2 Welch t-test (completed vs not completed): means={a.mean():.2f} vs {b.mean():.2f}, t={t:.3f}, p={p2:.4g}")
print("Decision:", "Group averages differ significantly" if p2 < .05 else "No statistically significant difference detected")

# 6. Outlier screening using IQR (flag only; do not automatically delete)
print("\n6. OUTLIER SCREENING (IQR method)")
for col in score_cols + ["Study_Hours_Per_Day","Attendance_Percent"]:
    q1, q3 = clean[col].quantile([.25,.75])
    iqr = q3-q1
    count = ((clean[col] < q1-1.5*iqr) | (clean[col] > q3+1.5*iqr)).sum()
    print(f"{col}: {count} potential outliers")

# Export tables
missing.rename("Missing_Count").to_csv(OUT/"missing_values.csv")
clean.describe(include="all").transpose().to_csv(OUT/"descriptive_statistics.csv")
clean.groupby("Test_Preparation", observed=False)["Average_Score"].agg(["count","mean","median","std"]).to_csv(OUT/"test_preparation_summary.csv")
clean.groupby("Parental_Education", observed=False)["Average_Score"].mean().to_csv(OUT/"parental_education_summary.csv")

# 7. Visual exploration
sns.set_theme()
fig, ax = plt.subplots(figsize=(8,5))
ax.hist(clean["Average_Score"], bins=20, edgecolor="black")
ax.set_title("Distribution of Student Average Scores")
fig.tight_layout(); fig.savefig(OUT/"score_distribution.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8,5))
ax.scatter(clean["Study_Hours_Per_Day"], clean["Average_Score"], alpha=.35)
x = clean["Study_Hours_Per_Day"].to_numpy(); y = clean["Average_Score"].to_numpy()
m, b = np.polyfit(x, y, 1); ax.plot(x, m*x+b)
ax.set_title("Study Hours vs Average Score")
fig.tight_layout(); fig.savefig(OUT/"study_hours_vs_score.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8,5))
groups = [clean.loc[clean["Test_Preparation"]==g, "Average_Score"].dropna() for g in ["Completed","Not Completed"]]
ax.boxplot(groups)
ax.set_xticks([1, 2], ["Completed", "Not Completed"])
ax.set_title("Average Score by Test Preparation")
fig.tight_layout(); fig.savefig(OUT/"test_preparation_comparison.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8,5))
corr_matrix = clean[score_cols + ["Study_Hours_Per_Day","Attendance_Percent"]].corr()
im = ax.imshow(corr_matrix, vmin=-1, vmax=1, cmap="coolwarm")
ax.set_xticks(range(len(corr_matrix.columns)), corr_matrix.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr_matrix.index)), corr_matrix.index)
for i in range(len(corr_matrix.index)):
    for j in range(len(corr_matrix.columns)):
        ax.text(j, i, f"{corr_matrix.iloc[i,j]:.2f}", ha="center", va="center")
fig.colorbar(im, ax=ax)
ax.set_title("Correlation Heatmap")
fig.tight_layout(); fig.savefig(OUT/"correlation_heatmap.png", dpi=160); plt.close(fig)

clean.to_csv(OUT/"cleaned_student_performance.csv", index=False)
print(f"\nCompleted. Outputs saved in {OUT}")
