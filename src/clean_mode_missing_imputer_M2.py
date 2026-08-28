# ============================================================
# CROP YIELD PREDICTION DATASET
# MODE MISSING VALUE IMPUTATION
#
# Numerical Missing Values  -> Mode
# Categorical Missing Values -> Mode
#
# Original Dataset is NOT Modified
# ============================================================


import os
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# ============================================================
# 1. FILE PATHS
# ============================================================

input_file = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")

output_file = os.path.join(BASE_DIR, "dataset", "crop_yield_clean_mode.csv")


# ============================================================
# 2. CHECK INPUT FILE
# ============================================================

if not os.path.exists(input_file):

    print("ERROR: Dataset file not found.")

    print("\nCheck the following path:")
    print(input_file)

    exit()


# ============================================================
# 3. LOAD ORIGINAL DATASET
# ============================================================

df = pd.read_csv(input_file)


print("=" * 70)
print("CROP YIELD DATASET - MODE IMPUTATION")
print("=" * 70)


print("\nOriginal Dataset:")
print(df.head())


print("\nOriginal Dataset Shape:")
print(df.shape)


# ============================================================
# 4. CREATE COPY
# ============================================================

# Original dataset is never modified.

data = df.copy()


# ============================================================
# 5. REMOVE LEADING AND TRAILING SPACES
# ============================================================

object_columns = (
    data
    .select_dtypes(include="object")
    .columns
)


for col in object_columns:

    data[col] = (
        data[col]
        .astype(str)
        .str.strip()
    )


print("\nLeading and trailing spaces removed.")


# ============================================================
# 6. IDENTIFY MISSING VALUES BEFORE CLEANING
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUES BEFORE CLEANING")
print("=" * 70)


missing_before = data.isnull().sum()

print(missing_before)


print("\nTotal Missing Values Before Cleaning:")

print(
    missing_before.sum()
)


# ============================================================
# 7. REMOVE DUPLICATE RECORDS
# ============================================================

duplicate_count = data.duplicated().sum()


print("\n" + "=" * 70)
print("DUPLICATE RECORDS")
print("=" * 70)


print(
    "Duplicate Records Found:",
    duplicate_count
)


data = data.drop_duplicates()


print(
    "Dataset Shape After Removing Duplicates:",
    data.shape
)


# ============================================================
# 8. IDENTIFY NUMERICAL COLUMNS
# ============================================================

numeric_columns = (
    data
    .select_dtypes(include=np.number)
    .columns
    .tolist()
)


print("\n" + "=" * 70)
print("NUMERICAL COLUMNS")
print("=" * 70)


print(numeric_columns)


# ============================================================
# 9. IDENTIFY CATEGORICAL COLUMNS
# ============================================================

categorical_columns = (
    data
    .select_dtypes(exclude=np.number)
    .columns
    .tolist()
)


print("\n" + "=" * 70)
print("CATEGORICAL COLUMNS")
print("=" * 70)


print(categorical_columns)


# ============================================================
# 10. MODE IMPUTATION FOR NUMERICAL COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("MODE IMPUTATION - NUMERICAL COLUMNS")
print("=" * 70)


for column in numeric_columns:

    missing_count = (
        data[column]
        .isnull()
        .sum()
    )


    if missing_count > 0:

        mode_values = (
            data[column]
            .mode()
        )


        if len(mode_values) > 0:

            mode_value = mode_values.iloc[0]


            print("\nColumn:", column)

            print(
                "Missing Values:",
                missing_count
            )

            print(
                "Mode Value Used:",
                mode_value
            )


            data[column] = (
                data[column]
                .fillna(mode_value)
            )

    else:

        print(
            "\nColumn:",
            column,
            "-> No missing values"
        )


# ============================================================
# 11. MODE IMPUTATION FOR CATEGORICAL COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("MODE IMPUTATION - CATEGORICAL COLUMNS")
print("=" * 70)


for column in categorical_columns:

    missing_count = (
        data[column]
        .isnull()
        .sum()
    )


    if missing_count > 0:

        mode_values = (
            data[column]
            .mode()
        )


        if len(mode_values) > 0:

            mode_value = mode_values.iloc[0]


            print("\nColumn:", column)

            print(
                "Missing Values:",
                missing_count
            )

            print(
                "Mode Value Used:",
                mode_value
            )


            data[column] = (
                data[column]
                .fillna(mode_value)
            )

    else:

        print(
            "\nColumn:",
            column,
            "-> No missing values"
        )


# ============================================================
# 12. MISSING VALUES AFTER CLEANING
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUES AFTER MODE IMPUTATION")
print("=" * 70)


missing_after = data.isnull().sum()


print(missing_after)


print("\nTotal Missing Values After Cleaning:")

print(
    missing_after.sum()
)


# ============================================================
# 13. DISPLAY PROCESSED DATASET
# ============================================================

print("\n" + "=" * 70)
print("PROCESSED DATASET")
print("=" * 70)


print(data.head())


print("\nProcessed Dataset Shape:")

print(data.shape)


# ============================================================
# 14. SAVE CLEANED DATASET
# ============================================================

output_folder = os.path.dirname(
    output_file
)


os.makedirs(
    output_folder,
    exist_ok=True
)


data.to_csv(
    output_file,
    index=False
)


# ============================================================
# 15. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("MODE IMPUTATION COMPLETED SUCCESSFULLY")
print("=" * 70)


print("\nOriginal Dataset is NOT Modified.")


print("\nDuplicate Records Removed:")

print(duplicate_count)


print("\nMissing Values Before Cleaning:")

print(missing_before.sum())


print("\nMissing Values After Cleaning:")

print(missing_after.sum())


print("\nOutput File:")

print(output_file)


print("\nFinal Dataset Shape:")

print(data.shape)


print("\n" + "=" * 70)
print("PROGRAM COMPLETED SUCCESSFULLY")
print("=" * 70)