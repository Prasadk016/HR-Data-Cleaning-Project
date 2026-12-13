
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, ttest_ind

# Load cleaned dataset
df = pd.read_csv("HR_Cleaned_Dataset.csv")

# 1. Descriptive statistics
print("\nDESCRIPTIVE STATISTICS")
print(df.describe().round(2))

# Mode of important columns
print("\nMODE")
for col in [
    "Age", "Gender", "Department",
    "Performance_Rating", "Job_Satisfaction"
]:
    print(col, ":", df[col].mode().iloc[0])

# 2. Department distribution
print("\nDEPARTMENT DISTRIBUTION")
print(df["Department"].value_counts())

# Department bar chart
df["Department"].value_counts().plot(
    kind="bar",
    title="Employees by Department"
)
plt.xlabel("Department")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig("department_chart.png")
plt.show()

# 3. Age histogram
df["Age"].hist(bins=10, edgecolor="black")
plt.title("Employee Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig("age_histogram.png")
plt.show()

# 4. Salary box plot
sns.boxplot(x=df["Annual_Salary_INR"])
plt.title("Annual Salary Distribution")
plt.xlabel("Annual Salary (INR)")
plt.tight_layout()
plt.savefig("salary_boxplot.png")
plt.show()

# 5. Attendance vs Performance scatter plot
sns.scatterplot(
    data=df,
    x="Attendance_Percent",
    y="Performance_Rating"
)
plt.title("Attendance vs Performance")
plt.tight_layout()
plt.savefig("attendance_performance.png")
plt.show()

# 6. Correlation analysis
print("\nCORRELATION ANALYSIS")

correlation_columns = [
    "Age",
    "Annual_Salary_INR",
    "Performance_Rating",
    "Attendance_Percent",
    "Job_Satisfaction"
]

correlation = df[correlation_columns].corr()

print(correlation.round(2))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("HR Data Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# Pearson correlation: Attendance and Performance
r, p = pearsonr(
    df["Attendance_Percent"],
    df["Performance_Rating"]
)

print("\nATTENDANCE AND PERFORMANCE TEST")
print("Correlation:", round(r, 3))
print("P-value:", round(p, 4))

if p < 0.05:
    print("The relationship is statistically significant.")
else:
    print("No statistically significant relationship found.")

# 7. Attrition distribution
print("\nATTRITION DISTRIBUTION")
print(df["Attrition"].value_counts())

df["Attrition"].value_counts().plot(
    kind="bar",
    title="Employee Attrition Distribution"
)
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig("attrition_chart.png")
plt.show()

# 8. Export statistical results
df.describe().T.to_excel("Week2_Statistical_Summary.xlsx")

correlation.to_excel("Week2_Correlation_Analysis.xlsx")

print("\nWEEK 2 ANALYSIS COMPLETED")
print("Charts and Excel reports have been saved.")
