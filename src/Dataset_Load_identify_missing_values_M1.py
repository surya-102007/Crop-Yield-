import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# ============================================================
# 1. Load the Crop Yield Dataset
# ============================================================

print("=" * 60)
print("1. LOAD THE DATASET")
print("=" * 60)

file_path = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")

try:

    # Read the CSV file
    df = pd.read_csv(file_path)

    print("\nDataset loaded successfully.")


    # ========================================================
    # 2. Retrieve Data in Different Ways
    # ========================================================

    print("\n" + "-" * 60)
    print("2. RETRIEVE DATA IN DIFFERENT WAYS")
    print("-" * 60)


    # --------------------------------------------------------
    # Display the first 5 rows
    # --------------------------------------------------------

    print("\n----- First 5 Rows -----")
    print(df.head())


    # --------------------------------------------------------
    # Display the first 6 columns
    # --------------------------------------------------------

    print("\n----- First 6 Columns -----")

    subset = df.iloc[:, 0:6]

    print(subset)


    # --------------------------------------------------------
    # Display the last 5 rows
    # --------------------------------------------------------

    print("\n----- Last 5 Rows -----")

    print(df.tail())


    # ========================================================
    # 3. Dataset Shape
    # ========================================================

    print("\n" + "-" * 60)
    print("3. DATASET SHAPE")
    print("-" * 60)

    print("Number of Rows    :", df.shape[0])
    print("Number of Columns :", df.shape[1])
    print("Dataset Shape     :", df.shape)


    # ========================================================
    # 4. Column Names
    # ========================================================

    print("\n" + "-" * 60)
    print("4. COLUMN NAMES")
    print("-" * 60)

    print(df.columns.tolist())


    # ========================================================
    # 5. Data Types
    # ========================================================

    print("\n" + "-" * 60)
    print("5. DATA TYPES")
    print("-" * 60)

    print(df.dtypes)


    # ========================================================
    # 6. Identify Missing Values
    # ========================================================

    print("\n" + "-" * 60)
    print("6. MISSING VALUES PER COLUMN")
    print("-" * 60)

    missing_counts = df.isnull().sum()

    print(missing_counts)


    # ========================================================
    # 7. Total Missing Values
    # ========================================================

    total_missing = df.isnull().sum().sum()

    print("\nTotal Missing Values:", total_missing)


    # ========================================================
    # 8. Missing Value Percentage
    # ========================================================

    print("\n" + "-" * 60)
    print("7. MISSING VALUE PERCENTAGE")
    print("-" * 60)

    missing_percentage = (
        df.isnull().sum()
        / len(df)
        * 100
    )

    print(
        missing_percentage.round(2)
    )


    # ========================================================
    # 9. Detect Duplicate Rows
    # ========================================================

    print("\n" + "-" * 60)
    print("8. DUPLICATE RECORDS")
    print("-" * 60)

    duplicate_rows = df[df.duplicated()]

    print(
        "Total Duplicate Rows:",
        len(duplicate_rows)
    )


    # ========================================================
    # 10. Display Duplicate Rows
    # ========================================================

    if not duplicate_rows.empty:

        print("\nFirst 5 Duplicate Rows:")

        print(
            duplicate_rows.head()
        )

    else:

        print(
            "No duplicate rows found."
        )


    # ========================================================
    # 11. Numerical Columns
    # ========================================================

    print("\n" + "-" * 60)
    print("9. NUMERICAL COLUMNS")
    print("-" * 60)

    numerical_columns = df.select_dtypes(
        include=["int64", "float64"]
    ).columns

    print(
        numerical_columns.tolist()
    )


    # ========================================================
    # 12. Missing Values in Numerical Columns
    # ========================================================

    print("\n" + "-" * 60)
    print("10. MISSING VALUES IN NUMERICAL COLUMNS")
    print("-" * 60)

    numerical_df = df[numerical_columns]

    print(
        numerical_df.isnull().sum()
    )


    # ========================================================
    # 13. Categorical Columns
    # ========================================================

    print("\n" + "-" * 60)
    print("11. CATEGORICAL COLUMNS")
    print("-" * 60)

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns

    print(
        categorical_columns.tolist()
    )


    # ========================================================
    # 14. Missing Values in Categorical Columns
    # ========================================================

    print("\n" + "-" * 60)
    print("12. MISSING VALUES IN CATEGORICAL COLUMNS")
    print("-" * 60)

    if len(categorical_columns) > 0:

        categorical_df = df[categorical_columns]

        print(
            categorical_df.isnull().sum()
        )

    else:

        print(
            "No categorical columns found."
        )


    # ========================================================
    # 15. Missing Values Heatmap
    # ========================================================

    print("\n" + "-" * 60)
    print("13. MISSING VALUES HEATMAP")
    print("-" * 60)

    plt.figure(
        figsize=(12, 6)
    )

    sns.heatmap(
        df.isnull(),
        cmap="viridis",
        cbar=False,
        yticklabels=False
    )

    plt.title(
        "Missing Values Heatmap - Crop Yield Dataset"
    )

    plt.xlabel("Columns")
    plt.ylabel("Rows")

    plt.tight_layout()

    plt.show()


    # ========================================================
    # 16. Final Dataset Summary
    # ========================================================

    print("\n" + "=" * 60)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 60)

    print(
        "Dataset Shape       :",
        df.shape
    )

    print(
        "Numerical Columns   :",
        len(numerical_columns)
    )

    print(
        "Categorical Columns :",
        len(categorical_columns)
    )

    print(
        "Total Missing Values:",
        total_missing
    )

    print(
        "Duplicate Records   :",
        len(duplicate_rows)
    )

    print("\nOriginal dataset was NOT modified.")

    print("=" * 60)


# ============================================================
# 17. Error Handling
# ============================================================

except FileNotFoundError:

    print("\nERROR:")
    print(
        "Dataset file was not found."
    )

    print("\nExpected file location:")
    print(file_path)


except Exception as e:

    print("\nAn error occurred:")
    print(e)