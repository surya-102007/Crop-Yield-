import os
# ==========================================================
# CROP YIELD PREDICTION DATASET
# DATA CLEANING + LABEL ENCODING
#
# Numerical Missing Values  -> Median
# Categorical Missing Values -> Mode
# Categorical Columns       -> Label Encoding
#
# Original Dataset is NOT Modified
# ==========================================================


import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# ==========================================================
# 1. FILE PATHS
# ==========================================================

input_file = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")

output_file = os.path.join(BASE_DIR, "dataset", "crop_yield_label_encode.csv")


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

df = pd.read_csv(input_file)


print("=" * 70)
print("CROP YIELD DATASET - LABEL ENCODING")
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


print(data.isnull().sum())


print("\nTotal Missing Values:")

print(
    data.isnull()
    .sum()
    .sum()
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
# 9. HANDLE MISSING NUMERICAL VALUES
# ==========================================================

print("\n" + "=" * 70)
print("MEDIAN IMPUTATION FOR NUMERICAL COLUMNS")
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
# 10. HANDLE MISSING CATEGORICAL VALUES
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
# 11. APPLY LABEL ENCODING
# ==========================================================

print("\n" + "=" * 70)
print("LABEL ENCODING")
print("=" * 70)


label_encoders = {}


for col in cat_cols:

    encoder = LabelEncoder()


    data[col] = encoder.fit_transform(
        data[col].astype(str)
    )


    label_encoders[col] = encoder


    print(
        "\nEncoded Column:",
        col
    )


    print(
        "Original Categories:"
    )

    print(
        list(encoder.classes_)
    )


    print(
        "Encoded Values:"
    )

    print(
        list(
            range(
                len(encoder.classes_)
            )
        )
    )


# ==========================================================
# 12. DISPLAY PROCESSED DATASET
# ==========================================================

print("\n" + "=" * 70)
print("PROCESSED DATASET")
print("=" * 70)


print(data.head())


print("\nProcessed Dataset Shape:")

print(data.shape)


print("\nProcessed Dataset Data Types:")

print(data.dtypes)


# ==========================================================
# 13. CHECK MISSING VALUES AFTER CLEANING
# ==========================================================

print("\n" + "=" * 70)
print("MISSING VALUES AFTER CLEANING")
print("=" * 70)


missing_after = data.isnull().sum()


print(missing_after)


print("\nTotal Missing Values After Cleaning:")

print(
    missing_after.sum()
)


# ==========================================================
# 14. SAVE CLEANED DATASET
# ==========================================================

data.to_csv(
    output_file,
    index=False
)


# ==========================================================
# 15. FINAL STATUS
# ==========================================================

print("\n" + "=" * 70)
print("LABEL ENCODING COMPLETED SUCCESSFULLY")
print("=" * 70)


print("\nOriginal Dataset is NOT Modified.")


print(
    "\nDuplicate Records Removed:",
    duplicate_count
)


print(
    "\nFinal Dataset Shape:",
    data.shape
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