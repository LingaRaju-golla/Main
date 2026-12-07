
import pandas as pd
import numpy as np
import os

# Create folders
os.makedirs("data/clean", exist_ok=True)

# Load raw datasets
subs = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")
plans = pd.read_csv("data/raw/plans.csv")

# Audit function
def audit_data(df, name):

    print("\n==========", name, "==========")

    print("\nDataset Shape:")
    print(df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (
            df.isnull().sum() / len(df) * 100
        ).round(2)
    })

    print(missing)

    print("\nExact Duplicate Rows:")
    print(df.duplicated().sum())


# Audit subscribers
audit_data(subs, "SUBSCRIBERS")

# Audit recharges
audit_data(recharges, "RECHARGES")

# Additional audit results
print("\nDistinct subscriber IDs:",
      subs["subscriber_id"].nunique())

print("Blank age:",
      subs["age"].isna().sum())

print("Invalid age:")
age_numeric = pd.to_numeric(subs["age"], errors="coerce")
print(((age_numeric < 10) | (age_numeric > 100)).sum())

print("Distinct raw cities:",
      subs["city"].nunique())

print("Distinct auto renew values:",
      subs["auto_renew"].nunique())

print("Blank payment modes:",
      subs["payment_mode"].isna().sum())

print("Blank next cycle recharge:",
      subs["next_cycle_recharge_inr"].isna().sum())

print("\nRecharge amount non-numeric:")
amount_numeric = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)
print(amount_numeric.isna().sum())

print("Distinct recharge statuses:",
      recharges["status"].nunique())

print("Distinct recharge IDs:",
      recharges["recharge_id"].nunique())




# ---------------------------------
# CLEAN SUBSCRIBERS
# ---------------------------------

# Remove exact duplicate rows
subs = subs.drop_duplicates().copy()

# Standardize city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}

subs["city"] = (
    subs["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .replace(city_mapping)
)

city_names = {
    "chennai": "Chennai",
    "mumbai": "Mumbai",
    "bengaluru": "Bengaluru",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata"
}

subs["city"] = subs["city"].map(city_names)

# Standardize auto renew
subs["auto_renew"] = (
    subs["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .replace({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# Convert age into numeric
subs["age"] = pd.to_numeric(
    subs["age"], errors="coerce"
)

# Invalid ages become missing
subs.loc[
    (subs["age"] < 10) | (subs["age"] > 100),
    "age"
] = np.nan

# Convert numeric columns
numeric_columns = [
    "tenure_months",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "next_cycle_recharge_inr",
    "churned"
]

for col in numeric_columns:
    subs[col] = pd.to_numeric(
        subs[col], errors="coerce"
    )

# Save cleaned subscribers
subs.to_csv(
    "data/clean/subscribers.csv",
    index=False
)

# Display results
print("\nCLEAN SUBSCRIBERS RESULTS")

print("\nShape:", subs.shape)

print("\nCity Counts:")
print(subs["city"].value_counts())

print("\nAuto Renew Counts:")
print(subs["auto_renew"].value_counts())

print("\nMissing Age:", subs["age"].isna().sum())

print("Missing Payment Mode:",
      subs["payment_mode"].isna().sum())

print("\nChurned Subscribers:",
      subs["churned"].sum())

print("Churn Percentage:",
      round(subs["churned"].mean() * 100, 2))



# ---------------------------------
# CLEAN RECHARGES
# ---------------------------------

# Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()

# Keep only valid subscribers
valid_ids = set(subs["subscriber_id"])

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

# Standardize status
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Create subscriber recharge lookup
monthly_lookup = subs.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

# Convert recharge amounts
recharges["amount_inr"] = (
    recharges["amount_inr"]
    .astype("string")
    .str.replace("INR", "", regex=False)
    .str.strip()
)

recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# Rebuild invalid amounts
missing_amount = recharges["amount_inr"].isna()

recharges.loc[missing_amount, "amount_inr"] = (
    recharges.loc[
        missing_amount, "subscriber_id"
    ].map(monthly_lookup)
)

# Parse recharge date
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# Save cleaned recharges
recharges.to_csv(
    "data/clean/recharges.csv",
    index=False
)

# Save plans unchanged
plans.to_csv(
    "data/clean/plans.csv",
    index=False
)

# Display results
print("\nCLEAN RECHARGES RESULTS")

print("Shape:", recharges.shape)

print("\nStatus Counts:")
print(recharges["status"].value_counts())

print("\nTotal Successful Recharge Amount:")
print(
    recharges.loc[
        recharges["status"] == "success",
        "amount_inr"
    ].sum()
)

print("\nCleaned Files Saved Successfully!")
