import os
# ============================================================
# Crop Yield Prediction Project
# M1 - Load and Understand Dataset
# ============================================================

import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# ============================================================
# 1. Load Dataset
# ============================================================

print("=" * 70)
print("1. LOAD THE DATASET")
print("=" * 70)

file_path = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")

try:

    # Read CSV dataset
    df = pd.read_csv(file_path)

    print("\nDataset loaded successfully.")


    # ========================================================
    # 2. Display Complete Dataset
    # ========================================================

    print("\n" + "-" * 70)
    print("2. DATASET CONTENTS")
    print("-" * 70)

    print(df)


    # ========================================================
    # 3. Dataset Shape
    # ========================================================

    print("\n" + "-" * 70)
    print("3. NUMBER OF ROWS AND COLUMNS")
    print("-" * 70)

    print("Rows    :", df.shape[0])
    print("Columns :", df.shape[1])
    print("Shape   :", df.shape)


    # ========================================================
    # 4. Column Names
    # ========================================================

    print("\n" + "-" * 70)
    print("4. COLUMN NAMES")
    print("-" * 70)

    print(df.columns.tolist())


    # ========================================================
    # 5. First 10 Records
    # ========================================================

    print("\n" + "-" * 70)
    print("5. FIRST 10 RECORDS")
    print("-" * 70)

    print(df.head(10))


    # ========================================================
    # 6. Last 10 Records
    # ========================================================

    print("\n" + "-" * 70)
    print("6. LAST 10 RECORDS")
    print("-" * 70)

    print(df.tail(10))


    # ========================================================
    # 7. Data Types
    # ========================================================

    print("\n" + "-" * 70)
    print("7. DATA TYPES OF COLUMNS")
    print("-" * 70)

    print(df.dtypes)


    # ========================================================
    # 8. Column Names with Data Types
    # ========================================================

    print("\n" + "-" * 70)
    print("8. COLUMN NAME AND DATA TYPE")
    print("-" * 70)

    print(
        f"{'Column Name':<30} {'Data Type':<15}"
    )

    print("-" * 50)

    for column in df.columns:

        print(
            f"{column:<30} "
            f"{str(df[column].dtype):<15}"
        )


    # ========================================================
    # 9. Dataset Information
    # ========================================================

    print("\n" + "-" * 70)
    print("9. DATASET INFORMATION")
    print("-" * 70)

    df.info()


    # ========================================================
    # 10. Numerical Columns
    # ========================================================

    print("\n" + "-" * 70)
    print("10. NUMERICAL COLUMNS")
    print("-" * 70)

    numeric_df = df.select_dtypes(
        include=["int64", "float64"]
    )

    print("Numerical Column Names:")
    print(numeric_df.columns.tolist())

    print("\nNumerical Data:")
    print(numeric_df)


    # ========================================================
    # 11. Missing Values in Numerical Columns
    # ========================================================

    print("\n" + "-" * 70)
    print("11. MISSING VALUES IN NUMERICAL COLUMNS")
    print("-" * 70)

    print(numeric_df.isnull().sum())

    total_missing_numeric = (
        numeric_df.isnull().sum().sum()
    )

    print(
        "\nTotal Missing Numerical Values:",
        total_missing_numeric
    )


    # ========================================================
    # 12. Float Columns
    # ========================================================

    print("\n" + "-" * 70)
    print("12. FLOAT COLUMNS")
    print("-" * 70)

    float_columns = df.select_dtypes(
        include=["float64"]
    ).columns

    print("Float Column Names:")

    for column in float_columns:
        print(column)

    print("\nMissing Values in Float Columns:")

    if len(float_columns) > 0:

        print(
            df[float_columns].isnull().sum()
        )

        print(
            "\nTotal Missing Float Values:",
            df[float_columns].isnull().sum().sum()
        )

    else:

        print("No float columns found.")


    # ========================================================
    # 13. Categorical Columns
    # ========================================================

    print("\n" + "-" * 70)
    print("13. CATEGORICAL / OBJECT COLUMNS")
    print("-" * 70)

    categorical_df = df.select_dtypes(
        include=["object", "category", "bool"]
    )

    print("Categorical Column Names:")
    print(categorical_df.columns.tolist())

    print("\nCategorical Data:")
    print(categorical_df)


    # ========================================================
    # 14. Missing Values in Categorical Columns
    # ========================================================

    print("\n" + "-" * 70)
    print("14. MISSING VALUES IN CATEGORICAL COLUMNS")
    print("-" * 70)

    if len(categorical_df.columns) > 0:

        print(
            categorical_df.isnull().sum()
        )

        total_missing_categorical = (
            categorical_df.isnull().sum().sum()
        )

        print(
            "\nTotal Missing Categorical Values:",
            total_missing_categorical
        )

    else:

        print("No categorical columns found.")


    # ========================================================
    # 15. Missing Values in Each Column
    # ========================================================

    print("\n" + "-" * 70)
    print("15. MISSING VALUES IN EACH COLUMN")
    print("-" * 70)

    print(df.isnull().sum())


    # ========================================================
    # 16. Total Missing Values
    # ========================================================

    total_missing = df.isnull().sum().sum()

    print("\nTotal Missing Values:", total_missing)


    # ========================================================
    # 17. Duplicate Records
    # ========================================================

    print("\n" + "-" * 70)
    print("16. DUPLICATE RECORDS")
    print("-" * 70)

    duplicate_count = df.duplicated().sum()

    print(
        "Number of Duplicate Records:",
        duplicate_count
    )


    # ========================================================
    # 18. Statistical Overview
    # ========================================================

    print("\n" + "-" * 70)
    print("17. STATISTICAL OVERVIEW")
    print("-" * 70)

    print(df.describe())


    # ========================================================
    # 19. Unique Values in Categorical Columns
    # ========================================================

    print("\n" + "-" * 70)
    print("18. UNIQUE VALUES IN CATEGORICAL COLUMNS")
    print("-" * 70)

    for column in categorical_df.columns:

        print("\nColumn:", column)

        print(
            "Number of Unique Values:",
            df[column].nunique()
        )

        print(
            "Unique Values:",
            df[column].dropna().unique()
        )


    # ========================================================
    # 20. Histogram of First Numerical Attribute
    # ========================================================

    print("\n" + "-" * 70)
    print("19. HISTOGRAM OF FIRST NUMERICAL ATTRIBUTE")
    print("-" * 70)

    if len(numeric_df.columns) > 0:

        first_numeric_column = numeric_df.columns[0]

        print(
            "Displaying histogram for:",
            first_numeric_column
        )

        plt.figure(figsize=(8, 5))

        plt.hist(
            df[first_numeric_column].dropna(),
            bins=10,
            edgecolor="black"
        )

        plt.title(
            f"Histogram of {first_numeric_column}"
        )

        plt.xlabel(first_numeric_column)
        plt.ylabel("Frequency")

        plt.grid(True)

        plt.tight_layout()

        plt.show()

    else:

        print(
            "No numerical columns available "
            "for histogram."
        )


    # ========================================================
    # 21. Final Summary
    # ========================================================

    print("\n" + "=" * 70)
    print("DATASET UNDERSTANDING COMPLETED")
    print("=" * 70)

    print("Dataset Shape       :", df.shape)
    print("Number of Columns   :", len(df.columns))
    print("Numerical Columns   :", len(numeric_df.columns))
    print(
        "Categorical Columns :",
        len(categorical_df.columns)
    )
    print("Missing Values      :", total_missing)
    print("Duplicate Records   :", duplicate_count)

    print("\nDataset Path:")
    print(file_path)

    print("=" * 70)


# ============================================================
# 22. Error Handling
# ============================================================

except FileNotFoundError:

    print("\nERROR:")
    print(
        f"The dataset was not found at:\n{file_path}"
    )

    print(
        "\nPlease make sure that "
        "crop_yield_raw.csv exists inside the dataset folder."
    )


except Exception as e:

    print("\nAn error occurred:")
    print(e)