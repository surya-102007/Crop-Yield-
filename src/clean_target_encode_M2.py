import os
# ==========================================================
# CROP YIELD PREDICTION DATASET
# DATA CLEANING + TARGET ENCODING
#
# Numerical Missing Values   -> Median
# Categorical Missing Values -> Mode
# Categorical Columns        -> Target Encoding
# Target Column              -> Yield
#
# Original Dataset is NOT Modified
# ==========================================================

import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# ==========================================================
# 1. FILE PATHS
# ==========================================================

input_file = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")

output_file = os.path.join(BASE_DIR, "dataset", "crop_yield_target_encode.csv")


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

df = pd.read_csv(input_file)

print("=" * 70)
print("CROP YIELD DATASET - TARGET ENCODING")
print("=" * 70)

print("\nOriginal Dataset:")
print(df.head())

print("\nOriginal Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())


# ==========================================================
# 3. CREATE COPY
# ==========================================================

# Original dataset remains unchanged.

data = df.copy()


# ==========================================================
# 4. REMOVE LEADING AND TRAILING SPACES
# ==========================================================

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


# ==========================================================
# 5. MISSING VALUES BEFORE CLEANING
# ==========================================================

print("\n" + "=" * 70)
print("MISSING VALUES BEFORE CLEANING")
print("=" * 70)

missing_before = data.isnull().sum()

print(missing_before)

print(
    "\nTotal Missing Values:",
    missing_before.sum()
)


# ==========================================================
# 6. REMOVE DUPLICATE RECORDS
# ==========================================================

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
    "Duplicate Records Removed:",
    duplicate_count
)

print(
    "Dataset Shape After Removing Duplicates:",
    data.shape
)


# ==========================================================
# 7. IDENTIFY NUMERICAL COLUMNS
# ==========================================================

num_cols = (
    data
    .select_dtypes(include=np.number)
    .columns
    .tolist()
)

print("\n" + "=" * 70)
print("NUMERICAL COLUMNS")
print("=" * 70)

print(num_cols)


# ==========================================================
# 8. IDENTIFY CATEGORICAL COLUMNS
# ==========================================================

cat_cols = (
    data
    .select_dtypes(exclude=np.number)
    .columns
    .tolist()
)

print("\n" + "=" * 70)
print("CATEGORICAL COLUMNS")
print("=" * 70)

print(cat_cols)


# ==========================================================
# 9. SELECT TARGET COLUMN
# ==========================================================

target_column = "Yield"


print("\n" + "=" * 70)
print("TARGET COLUMN")
print("=" * 70)

print(
    "Target Column:",
    target_column
)


# Check whether target column exists

if target_column not in data.columns:

    raise Exception(
        f"Target column '{target_column}' "
        "not found in dataset."
    )


# ==========================================================
# 10. FILL MISSING NUMERICAL VALUES WITH MEDIAN
# ==========================================================

print("\n" + "=" * 70)
print("MEDIAN IMPUTATION")
print("=" * 70)

for col in num_cols:

    missing_count = data[col].isnull().sum()

    if missing_count > 0:

        median_value = data[col].median()

        print("\nColumn:", col)

        print(
            "Missing Values:",
            missing_count
        )

        print(
            "Median Value:",
            median_value
        )

        data[col] = (
            data[col]
            .fillna(median_value)
        )


# ==========================================================
# 11. FILL MISSING CATEGORICAL VALUES WITH MODE
# ==========================================================

print("\n" + "=" * 70)
print("MODE IMPUTATION")
print("=" * 70)

for col in cat_cols:

    missing_count = data[col].isnull().sum()

    if missing_count > 0:

        mode_values = data[col].mode()

        if len(mode_values) > 0:

            mode_value = mode_values.iloc[0]

            print("\nColumn:", col)

            print(
                "Missing Values:",
                missing_count
            )

            print(
                "Mode Value:",
                mode_value
            )

            data[col] = (
                data[col]
                .fillna(mode_value)
            )


# ==========================================================
# 12. APPLY TARGET ENCODING
# ==========================================================

print("\n" + "=" * 70)
print("TARGET ENCODING")
print("=" * 70)


target_encoded_df = pd.DataFrame()


for col in cat_cols:

    # Target column is not encoded
    if col != target_column:

        print(
            "\nEncoding Categorical Column:",
            col
        )


        # Calculate mean Yield for each category

        encoding_map = (
            data
            .groupby(col)[target_column]
            .mean()
        )


        print(
            "Number of Categories:",
            len(encoding_map)
        )


        # Replace categories with
        # corresponding mean Yield

        target_encoded_df[
            "Target_" + col
        ] = data[col].map(
            encoding_map
        )


# ==========================================================
# 13. COMBINE NUMERICAL FEATURES
#    AND TARGET-ENCODED FEATURES
# ==========================================================

numeric_df = (
    data[num_cols]
    .reset_index(drop=True)
)


target_encoded_df = (
    target_encoded_df
    .reset_index(drop=True)
)


final_output = pd.concat(
    [
        numeric_df,
        target_encoded_df
    ],
    axis=1
)


# ==========================================================
# 14. CHECK MISSING VALUES
# ==========================================================

print("\n" + "=" * 70)
print("MISSING VALUES AFTER TARGET ENCODING")
print("=" * 70)

missing_after = final_output.isnull().sum()

print(missing_after)

print(
    "\nTotal Missing Values After Cleaning:",
    missing_after.sum()
)


# ==========================================================
# 15. DISPLAY FINAL DATASET
# ==========================================================

print("\n" + "=" * 70)
print("FINAL TARGET-ENCODED DATASET")
print("=" * 70)

print(final_output.head())

print(
    "\nFinal Dataset Shape:",
    final_output.shape
)

print(
    "\nFinal Dataset Columns:"
)

print(
    final_output.columns.tolist()
)


# ==========================================================
# 16. SAVE FINAL DATASET
# ==========================================================

final_output.to_csv(
    output_file,
    index=False
)


# ==========================================================
# 17. FINAL STATUS
# ==========================================================

print("\n" + "=" * 70)
print("TARGET ENCODING COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    "\nOriginal Dataset is NOT Modified."
)

print(
    "\nDuplicate Records Removed:",
    duplicate_count
)

print(
    "\nOriginal Dataset Shape:",
    df.shape
)

print(
    "\nFinal Dataset Shape:",
    final_output.shape
)

print(
    "\nTotal Missing Values After Cleaning:",
    missing_after.sum()
)

print(
    "\nOutput File:"
)

print(output_file)

print("\n" + "=" * 70)
print("PROGRAM COMPLETED SUCCESSFULLY")
print("=" * 70)