import os
# ==========================================================
# CROP YIELD PREDICTION DATASET
# DATA CLEANING + ONE-HOT ENCODING
#
# Numerical Missing Values   -> Median
# Categorical Missing Values -> Mode
# Categorical Columns        -> One-Hot Encoding
#
# Original Dataset is NOT Modified
# ==========================================================


import pandas as pd
import numpy as np

from sklearn.preprocessing import OneHotEncoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# ==========================================================
# 1. FILE PATHS
# ==========================================================

input_file = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")

output_file = os.path.join(BASE_DIR, "dataset", "crop_yield_one_hot_encode.csv")


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

df = pd.read_csv(input_file)


print("=" * 70)
print("CROP YIELD DATASET - ONE-HOT ENCODING")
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


print("\nTotal Missing Values:")

print(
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
# 9. MEDIAN IMPUTATION FOR NUMERICAL COLUMNS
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
# 10. MODE IMPUTATION FOR CATEGORICAL COLUMNS
# ==========================================================

print("\n" + "=" * 70)
print("MODE IMPUTATION FOR CATEGORICAL COLUMNS")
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
# 11. ONE-HOT ENCODING
# ==========================================================

print("\n" + "=" * 70)
print("ONE-HOT ENCODING")
print("=" * 70)


if len(cat_cols) > 0:

    encoder = OneHotEncoder(
        sparse_output=False,
        handle_unknown="ignore"
    )


    # Encode categorical columns

    encoded_values = encoder.fit_transform(
        data[cat_cols]
    )


    # Create DataFrame containing encoded columns

    encoded_df = pd.DataFrame(
        encoded_values,
        columns=encoder.get_feature_names_out(
            cat_cols
        )
    )


    # Reset indexes before combining

    numeric_df = (
        data[num_cols]
        .reset_index(drop=True)
    )


    encoded_df = (
        encoded_df
        .reset_index(drop=True)
    )


    # Combine numerical and encoded columns

    final_output = pd.concat(
        [
            numeric_df,
            encoded_df
        ],
        axis=1
    )


else:

    final_output = data.copy()


# ==========================================================
# 12. DISPLAY ENCODED COLUMNS
# ==========================================================

print("\nEncoded Dataset Columns:")

print(
    final_output.columns.tolist()
)


# ==========================================================
# 13. DISPLAY PROCESSED DATASET
# ==========================================================

print("\n" + "=" * 70)
print("PROCESSED DATASET")
print("=" * 70)


print(final_output.head())


print("\nFinal Dataset Shape:")

print(final_output.shape)


# ==========================================================
# 14. CHECK MISSING VALUES AFTER CLEANING
# ==========================================================

print("\n" + "=" * 70)
print("MISSING VALUES AFTER ONE-HOT ENCODING")
print("=" * 70)


missing_after = final_output.isnull().sum()


print(missing_after)


print("\nTotal Missing Values After Cleaning:")

print(
    missing_after.sum()
)


# ==========================================================
# 15. SAVE FINAL DATASET
# ==========================================================

final_output.to_csv(
    output_file,
    index=False
)


# ==========================================================
# 16. FINAL STATUS
# ==========================================================

print("\n" + "=" * 70)
print("ONE-HOT ENCODING COMPLETED SUCCESSFULLY")
print("=" * 70)


print("\nOriginal Dataset is NOT Modified.")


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


print("\nOutput File:")

print(output_file)


print("\n" + "=" * 70)
print("PROGRAM COMPLETED SUCCESSFULLY")
print("=" * 70)