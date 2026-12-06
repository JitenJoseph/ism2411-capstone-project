"""

ISM 2411 Capstone: Finance Dataset
Author: Jiten Joseph
Date: December 6, 2026

Business Questions:
1. Which loan term length generates the highest returns relative to loan amount?
2. Do borrowers with lower credit scores pay higher interest rates to compensate for financial losses?
3. Are smaller businesses more likely to default than larger businesses within the same industry?

AI Disclosure: ChatGPT was used for pandas syntax, debugging and chart and code examples.
"""





import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Load
os.makedirs("charts", exist_ok=True)

df = pd.read_csv("data/capstone_finance.csv")

print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

print(df["Industry"].value_counts())
print(df["Region"].value_counts())
print(df["Loan Status"].value_counts())
print(df.duplicated().sum())

# 2. Clean
# Observation: The dataset has 40 duplicate rows
# Decision: Remove duplicate rows
df = df.drop_duplicates()

# Observation: Column names have capital letters 
# Decision: Make the column names consistent for all of them

df.columns = df.columns.str.lower().str.replace(" ", "_")

print(df.isnull().sum())

# Observation: The Region has 128 missing values
# Decision: Fix the missing regions by inserting Unknown
# to keep all of the others records

df["region"] = df["region"].fillna("Unknown")
print(df.isnull().sum())

print(df["credit_score"].median())

# Observation: The credit score column has missing values
# Decision: Keep missing scores so borrowers are not assigned to an
# incorrect credit score group during the interest and return analysis.

print(df.isnull().sum())


# Observation: The application dates have missing values and wrong formats
# Decision: Change the application dates to the correct format. Keep the 
# 50 missing dates.

df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")
print(df.isnull().sum())

print(df["application_date"].head(20))

print(df.dtypes)

print(df["loan_amount"].head(10))
print(df["profit"].head(10))



# Observation: The profits and loan amounts have dollar signs in front
# Decision: Remove the dollar signs and change the values to 
# numbers in order for the numbers to be calculated


df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "")
df["loan_amount"] = pd.to_numeric(df["loan_amount"], errors="coerce")

print(df["loan_amount"].head(10))

df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "")
df["profit"] = pd.to_numeric(df["profit"], errors="coerce")

# Observation: Some profit values are negative
# Decision: Keep negative profits because they represent
# financial losses and are necessary for the analysis

print(df["profit"].head(10))

print(df.describe().T)

print(df["employees"].value_counts().sort_index())

print(df[df["employees"] == 9999])


# Observation: Three of the records have a very high employee count
# Decision: Change the counts with missing values to keep the records without 
# changing anything 
df["employees"] = df["employees"].replace(9999, float("nan"))
print(df["employees"].max())

print(df["industry"].value_counts())


# Observation: The industry names have incorrect capitalization
# Decision: Make the capitalization correct 
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())


# Observation: The words Restaurants and Construction are not spelled correctly
# Decision: Fix the spelling errors so they are grouped correctly
df["industry"] = df["industry"].replace("Resturants", "Restaurants")
df["industry"] = df["industry"].replace("Constrction", "Construction")

print(df["industry"].value_counts())


# Verify the cleaned data
print(df.shape)
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.dtypes)
print(df.describe().T)


# 3: Derived Columns

df["application_year"] = df["application_date"].dt.year

print(df["application_year"].head())

df["application_month"] = df["application_date"].dt.month

print(df["application_month"].head())

df["profit_ratio"] = df["profit"] / df["loan_amount"]
print(df["profit_ratio"].head())

print(df.shape)
print(df.columns)



# Group borrowers based on their credit scores

df["credit_group"] = pd.cut(
    df["credit_score"],
    bins=[0, 649, 699, 749, 850],
    labels=["Below 650", "650-699", "700-749", "750+"]
)

# Group businesses based on their number of employees
# Small businesses: 0-10 employees
# Medium businesses: 11-50 employees
# Large businesses: More than 50 employees

df["business_size"] = pd.cut(
    df["employees"],
    bins=[-1, 10, 50, float("inf")],
    labels=["Small", "Medium", "Large"]
)

# Identify loans that have defaulted

df["is_default"] = df["loan_status"] == "Default"

print(df["credit_group"].value_counts())
print(df["business_size"].value_counts())
print(df["is_default"].value_counts())


# 4: Descriptive Summary

print(df.describe().T)

print(df["industry"].value_counts())
print(df["region"].value_counts())
print(df["loan_status"].value_counts())


print("Total loan amount:", df["loan_amount"].sum())
print("Average loan amount:", df["loan_amount"].mean())
print("Median loan amount:", df["loan_amount"].median())

print("Total profit:", df["profit"].sum())
print("Average profit:", df["profit"].mean())


# 5. Business Question 1
# Which loan term length generates the highest returns relative to loan amount?

term_profit = df.groupby("term_months")["profit"].sum()
term_loan_amount = df.groupby("term_months")["loan_amount"].sum()
term_return = (term_profit / term_loan_amount) * 100

print("Total profit by loan term:")
print(term_profit)
print("Total loan amount by loan term:")
print(term_loan_amount)
print("Percentage return by loan term:")
print(term_return.round(2))

plt.figure(figsize=(9, 5))
term_return.plot(kind="bar", color="steelblue")
plt.title("Recorded Return by Loan Term Length")
plt.xlabel("Loan Term (Months)")
plt.ylabel("Return Relative to Loan Amount (%)")
plt.axhline(0, color="black", linewidth=1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/loan_term_returns.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Interpretation: The 60-month term has the highest recorded return (0.70%), while all other terms have negative returns.

# 6. Business Question 2
# Do borrowers with lower credit scores pay higher interest rates
# to compensate for financial losses?

credit_interest = df.groupby("credit_group", observed=True)["interest_rate"].mean()
credit_profit = df.groupby("credit_group", observed=True)["profit"].sum()
credit_loan_amount = df.groupby("credit_group", observed=True)["loan_amount"].sum()
credit_return = (credit_profit / credit_loan_amount) * 100

print("Average interest rate by credit score:")
print(credit_interest.round(2))
print("Total profit by credit score:")
print(credit_profit.round(2))
print("Percentage return by credit score:")
print(credit_return.round(2))

# Chart 1: Average interest rates by credit score
plt.figure(figsize=(9, 5))
credit_interest.plot(kind="bar", color="steelblue")
plt.title("Average Interest Rate by Credit Score")
plt.xlabel("Credit Score Range")
plt.ylabel("Average Interest Rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/credit_score_interest.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Interpretation: Borrowers below 650 have an average interest rate of 12.88%, compared with 7.19% for borrowers at 750 or above.

# Chart 2: Returns by credit score
plt.figure(figsize=(9, 5))
credit_return.plot(kind="bar", color="seagreen")
plt.title("Recorded Return by Credit Score")
plt.xlabel("Credit Score Range")
plt.ylabel("Return Relative to Loan Amount (%)")
plt.axhline(0, color="black", linewidth=1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("charts/credit_score_returns.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Interpretation: Despite higher interest rates, borrowers below 650 generate a negative recorded return of 3.30%, so their recorded profits do not offset losses.

# 7. Business Question 3
# Are smaller businesses more likely to default than larger businesses
# within the same industry?

industry_default = df.groupby(["industry", "business_size"], observed=True)["is_default"].mean() * 100
industry_default = industry_default.unstack()
industry_counts = df.groupby(["industry", "business_size"], observed=True)["is_default"].count()
industry_counts = industry_counts.unstack()

print("Default rates by industry and business size:")
print(industry_default.round(2))
print("Number of loans by industry and business size:")
print(industry_counts)

plt.figure(figsize=(12, 7))
sns.heatmap(industry_default, annot=True, fmt=".1f", cmap="YlOrRd",
            cbar_kws={"label": "Default Rate (%)"})
plt.title("Default Rates by Industry and Business Size")
plt.xlabel("Business Size")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/business_size_defaults.png", dpi=150, bbox_inches="tight")
plt.show()
plt.close()
# Interpretation: Small businesses have higher observed default rates than large businesses in five of eight industries, including restaurants (21.14% versus 15.79%), but the pattern is not consistent.

# 8. Save Clean Data
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
