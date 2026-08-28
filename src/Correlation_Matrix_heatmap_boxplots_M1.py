# ============================================================
# Crop Yield Prediction
# M1 - Load and Understand Dataset
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# ============================================================
# 1. File Path
# ============================================================

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")


# ============================================================
# 2. Check Dataset File
# ============================================================

print("=" * 70)
print("CROP YIELD PREDICTION - DATASET LOADING")
print("=" * 70)

if not os.path.exists(DATASET_PATH):

    print("\nERROR: Dataset file not found.")
    print("Expected file:")
    print(DATASET_PATH)

    raise FileNotFoundError(
        "crop_yield_raw.csv was not found."
    )


# ============================================================
# 3. Load Dataset
# ============================================================

df = pd.read_csv(DATASET_PATH)

print("\nDataset loaded successfully.")


# ============================================================
# 4. Display Complete Dataset
# ============================================================

print("\n" + "=" * 70)
print("1. DATASET CONTENTS")
print("=" * 70)

print(df)


# ============================================================
# 5. Display First 10 Records
# ============================================================

print("\n" + "=" * 70)
print("2. FIRST 10 RECORDS")
print("=" * 70)

print(df.head(10))


# ============================================================
# 6. Display Last 10 Records
# ============================================================

print("\n" + "=" * 70)
print("3. LAST 10 RECORDS")
print("=" * 70)

print(df.tail(10))


# ============================================================
# 7. Dataset Shape
# ============================================================

print("\n" + "=" * 70)
print("4. DATASET SHAPE")
print("=" * 70)

rows, columns = df.shape

print("Number of Rows    :", rows)
print("Number of Columns :", columns)
print("Dataset Shape     :", df.shape)


# ============================================================
# 8. Column Names
# ============================================================

print("\n" + "=" * 70)
print("5. COLUMN NAMES")
print("=" * 70)

for index, column in enumerate(df.columns, start=1):

    print(f"{index}. {column}")


# ============================================================
# 9. Data Types
# ============================================================

print("\n" + "=" * 70)
print("6. DATA TYPES")
print("=" * 70)

print(df.dtypes)


# ============================================================
# 10. Column Name + Data Type
# ============================================================

print("\n" + "=" * 70)
print("7. COLUMN NAME AND DATA TYPE")
print("=" * 70)

print("\nColumn Name\t\tData Type")
print("-" * 50)

for column in df.columns:

    print(
        f"{column:<25} {df[column].dtype}"
    )


# ============================================================
# 11. Dataset Information
# ============================================================

print("\n" + "=" * 70)
print("8. DATASET INFORMATION")
print("=" * 70)

df.info()


# ============================================================
# 12. Numerical Columns
# ============================================================

print("\n" + "=" * 70)
print("9. NUMERICAL COLUMNS")
print("=" * 70)

numeric_df = df.select_dtypes(
    include=np.number
)

print("Numerical Columns:")

for column in numeric_df.columns:

    print("-", column)


# ============================================================
# 13. Categorical Columns
# ============================================================

print("\n" + "=" * 70)
print("10. CATEGORICAL COLUMNS")
print("=" * 70)

categorical_df = df.select_dtypes(
    include=["object", "category", "bool"]
)

print("Categorical Columns:")

for column in categorical_df.columns:

    print("-", column)


# ============================================================
# 14. Missing Values
# ============================================================

print("\n" + "=" * 70)
print("11. MISSING VALUES")
print("=" * 70)

missing_values = df.isnull().sum()

print(missing_values)

print(
    "\nTotal Missing Values:",
    missing_values.sum()
)


# ============================================================
# 15. Missing Values by Data Type
# ============================================================

print("\n" + "=" * 70)
print("12. MISSING NUMERICAL VALUES")
print("=" * 70)

if len(numeric_df.columns) > 0:

    print(
        numeric_df.isnull().sum()
    )

    print(
        "\nTotal Missing Numerical Values:",
        numeric_df.isnull().sum().sum()
    )


print("\n" + "=" * 70)
print("13. MISSING CATEGORICAL VALUES")
print("=" * 70)

if len(categorical_df.columns) > 0:

    print(
        categorical_df.isnull().sum()
    )

    print(
        "\nTotal Missing Categorical Values:",
        categorical_df.isnull().sum().sum()
    )


# ============================================================
# 16. Duplicate Records
# ============================================================

print("\n" + "=" * 70)
print("14. DUPLICATE RECORDS")
print("=" * 70)

duplicate_count = df.duplicated().sum()

print(
    "Number of Duplicate Records:",
    duplicate_count
)

if duplicate_count > 0:

    print("\nFirst 5 Duplicate Records:")

    print(
        df[df.duplicated()].head()
    )

else:

    print("No duplicate records found.")


# ============================================================
# 17. Statistical Summary
# ============================================================

print("\n" + "=" * 70)
print("15. STATISTICAL SUMMARY")
print("=" * 70)

print(
    df.describe(include="all")
)


# ============================================================
# 18. Unique Values
# ============================================================

print("\n" + "=" * 70)
print("16. UNIQUE VALUES PER COLUMN")
print("=" * 70)

for column in df.columns:

    print(
        f"{column:<30} : "
        f"{df[column].nunique()} unique values"
    )


# ============================================================
# 19. Display Sample Values of Categorical Columns
# ============================================================

print("\n" + "=" * 70)
print("17. CATEGORICAL VALUE EXAMPLES")
print("=" * 70)

for column in categorical_df.columns:

    print(f"\n{column}:")

    print(
        df[column]
        .dropna()
        .unique()[:20]
    )


# ============================================================
# 20. CGPA-style Numeric Distribution
#    Automatically selects first numerical column
# ============================================================

if len(numeric_df.columns) > 0:

    first_numeric_column = numeric_df.columns[0]

    print("\n" + "=" * 70)
    print(
        f"18. HISTOGRAM OF {first_numeric_column}"
    )
    print("=" * 70)

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        df[first_numeric_column].dropna(),
        bins=10,
        edgecolor="black"
    )

    plt.title(
        f"Histogram of {first_numeric_column}"
    )

    plt.xlabel(
        first_numeric_column
    )

    plt.ylabel("Frequency")

    plt.grid(True)

    plt.tight_layout()

    plt.show()


# ============================================================
# 21. Final Message
# ============================================================

print("\n" + "=" * 70)
print("DATASET UNDERSTANDING COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    "Rows              :", df.shape[0]
)

print(
    "Columns           :", df.shape[1]
)

print(
    "Numerical Columns  :",
    len(numeric_df.columns)
)

print(
    "Categorical Columns:",
    len(categorical_df.columns)
)

print(
    "Missing Values     :",
    df.isnull().sum().sum()
)

print(
    "Duplicate Records  :",
    df.duplicated().sum()
)

print("=" * 70)