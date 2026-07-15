import os

import matplotlib.pyplot as plt
import pandas as pd


# create charts folder if it does not exist
os.makedirs("charts", exist_ok=True)


# -------------------------------------------------
# 1. load the cleaned dataset
# -------------------------------------------------

df = pd.read_csv("cleaned_data.csv")

print("dataset loaded successfully.\n")


# -------------------------------------------------
# 2. understand the dataset
# -------------------------------------------------

print("first five rows:")
print(df.head())

print("\ndataset shape:")
print(df.shape)

print("\ncolumn names:")
print(df.columns.tolist())

print("\ndata types:")
print(df.dtypes)

print("\nmissing values:")
print(df.isnull().sum())

print("\nduplicate rows:")
print(df.duplicated().sum())


# -------------------------------------------------
# 3. convert date column
# -------------------------------------------------

df["join_date"] = pd.to_datetime(
    df["join_date"],
    errors="coerce"
)

df["join_month"] = df["join_date"].dt.month_name()


# -------------------------------------------------
# 4. basic statistics
# -------------------------------------------------

statistics = df[["age", "amount"]].describe()

print("\nbasic statistics:")
print(statistics)

statistics.to_csv("statistics_summary.csv")


# -------------------------------------------------
# 5. calculate individual statistics
# -------------------------------------------------

customer_count = df["customer_id"].count()

average_age = df["age"].mean()
median_age = df["age"].median()
minimum_age = df["age"].min()
maximum_age = df["age"].max()

average_amount = df["amount"].mean()
median_amount = df["amount"].median()
minimum_amount = df["amount"].min()
maximum_amount = df["amount"].max()
total_amount = df["amount"].sum()

print("\nindividual statistics:")
print("customer count:", customer_count)
print("average age:", round(average_age, 2))
print("median age:", round(median_age, 2))
print("minimum age:", minimum_age)
print("maximum age:", maximum_age)

print("average amount:", round(average_amount, 2))
print("median amount:", round(median_amount, 2))
print("minimum amount:", minimum_amount)
print("maximum amount:", maximum_amount)
print("total amount:", round(total_amount, 2))


# -------------------------------------------------
# 6. city-wise analysis
# -------------------------------------------------

city_count = df["city"].value_counts()

city_amount = (
    df.groupby("city")["amount"]
    .agg(["count", "mean", "sum"])
    .round(2)
    .sort_values("sum", ascending=False)
)

print("\ncustomer count by city:")
print(city_count)

print("\ncity-wise amount analysis:")
print(city_amount)

city_amount.to_csv("city_analysis.csv")


# -------------------------------------------------
# 7. monthly trend analysis
# -------------------------------------------------

monthly_amount = (
    df.groupby(df["join_date"].dt.to_period("M"))["amount"]
    .sum()
    .sort_index()
)

monthly_amount.index = monthly_amount.index.astype(str)

print("\nmonthly amount trend:")
print(monthly_amount)

monthly_amount.to_csv(
    "monthly_trend.csv",
    header=["total_amount"]
)


# -------------------------------------------------
# 8. outlier detection using iqr
# -------------------------------------------------

q1 = df["amount"].quantile(0.25)
q3 = df["amount"].quantile(0.75)

iqr = q3 - q1

lower_limit = q1 - 1.5 * iqr
upper_limit = q3 + 1.5 * iqr

outliers = df[
    (df["amount"] < lower_limit) |
    (df["amount"] > upper_limit)
]

print("\noutlier analysis:")
print("q1:", round(q1, 2))
print("q3:", round(q3, 2))
print("iqr:", round(iqr, 2))
print("lower limit:", round(lower_limit, 2))
print("upper limit:", round(upper_limit, 2))
print("number of outliers:", len(outliers))

if outliers.empty:
    print("no amount outliers found.")
else:
    print(outliers)

outliers.to_csv("outliers.csv", index=False)


# -------------------------------------------------
# 9. correlation analysis
# -------------------------------------------------

correlation = df[["age", "amount"]].corr()

print("\ncorrelation matrix:")
print(correlation)

age_amount_correlation = correlation.loc[
    "age",
    "amount"
]

print(
    "\ncorrelation between age and amount:",
    round(age_amount_correlation, 2)
)

correlation.to_csv("correlation_matrix.csv")


# -------------------------------------------------
# 10. create age distribution chart
# -------------------------------------------------

plt.figure(figsize=(8, 5))
plt.hist(df["age"], bins=5, edgecolor="black")

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of Customers")

plt.tight_layout()
plt.savefig("charts/age_distribution.png")
plt.close()


# -------------------------------------------------
# 11. create city customer count chart
# -------------------------------------------------

plt.figure(figsize=(8, 5))
city_count.plot(kind="bar")

plt.title("Customer Count by City")
plt.xlabel("City")
plt.ylabel("Number of Customers")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("charts/customer_count_by_city.png")
plt.close()


# -------------------------------------------------
# 12. create city amount chart
# -------------------------------------------------

plt.figure(figsize=(8, 5))
city_amount["sum"].plot(kind="bar")

plt.title("Total Amount by City")
plt.xlabel("City")
plt.ylabel("Total Amount")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("charts/total_amount_by_city.png")
plt.close()


# -------------------------------------------------
# 13. create monthly trend chart
# -------------------------------------------------

plt.figure(figsize=(8, 5))
monthly_amount.plot(marker="o")

plt.title("Monthly Amount Trend")
plt.xlabel("Month")
plt.ylabel("Total Amount")
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig("charts/monthly_amount_trend.png")
plt.close()


# -------------------------------------------------
# 14. create amount boxplot
# -------------------------------------------------

plt.figure(figsize=(8, 5))
plt.boxplot(df["amount"])

plt.title("Amount Boxplot")
plt.ylabel("Amount")

plt.tight_layout()
plt.savefig("charts/amount_boxplot.png")
plt.close()


# -------------------------------------------------
# 15. create age and amount scatter plot
# -------------------------------------------------

plt.figure(figsize=(8, 5))
plt.scatter(df["age"], df["amount"])

plt.title("Age vs Amount")
plt.xlabel("Age")
plt.ylabel("Amount")

plt.tight_layout()
plt.savefig("charts/age_vs_amount.png")
plt.close()


# -------------------------------------------------
# 16. find key observations
# -------------------------------------------------

highest_city = city_amount["sum"].idxmax()
highest_city_amount = city_amount["sum"].max()

most_common_city = city_count.idxmax()
most_common_city_count = city_count.max()

highest_customer = df.loc[df["amount"].idxmax()]
lowest_customer = df.loc[df["amount"].idxmin()]


# -------------------------------------------------
# 17. create summary report
# -------------------------------------------------

summary = f"""
exploratory data analysis summary

1. dataset overview
total customers: {customer_count}
total columns: {df.shape[1]}
missing values: {df.isnull().sum().sum()}
duplicate rows: {df.duplicated().sum()}

2. age analysis
average age: {average_age:.2f}
median age: {median_age:.2f}
minimum age: {minimum_age}
maximum age: {maximum_age}

3. amount analysis
total amount: {total_amount:.2f}
average amount: {average_amount:.2f}
median amount: {median_amount:.2f}
minimum amount: {minimum_amount:.2f}
maximum amount: {maximum_amount:.2f}

4. city analysis
city with most customers: {most_common_city}
number of customers: {most_common_city_count}
city with highest total amount: {highest_city}
highest city amount: {highest_city_amount:.2f}

5. customer analysis
highest amount customer: {highest_customer["name"]}
highest amount: {highest_customer["amount"]:.2f}
lowest amount customer: {lowest_customer["name"]}
lowest amount: {lowest_customer["amount"]:.2f}

6. outlier analysis
q1: {q1:.2f}
q3: {q3:.2f}
iqr: {iqr:.2f}
number of amount outliers: {len(outliers)}

7. correlation analysis
correlation between age and amount: {age_amount_correlation:.2f}

8. conclusion
the dataset was analyzed using descriptive statistics,
group analysis, trend analysis, outlier detection,
correlation analysis and data visualizations.
"""

with open("eda_summary.txt", "w", encoding="utf-8") as file:
    file.write(summary)

print(summary)

print("eda project completed successfully.")
print("statistics and analysis files created.")
print("charts saved inside the charts folder.")