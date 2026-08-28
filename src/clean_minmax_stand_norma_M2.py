# ============================================================
# CROP YIELD PREDICTION DATASET
#
# Numeric Column Pre-processing Techniques
# Mean, Median, Mode
# Feature Scaling, Standardization, Normalization
#
# Output:
# crop_yield_minmax_standard_normalized.csv
# ============================================================

import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import (

    StandardScaler,
    MinMaxScaler,
    Normalizer
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ============================================================
# 1. FILE PATHS
# ============================================================

input_file = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")

output_folder = os.path.join(BASE_DIR, "dataset")

output_file = os.path.join(
    output_folder,
    "crop_yield_minmax_standard_normalized.csv"
)


# ============================================================
# 2. CHECK DATASET FILE
# ============================================================

if not os.path.exists(input_file):

    print("ERROR: Dataset file not found.")
    print("Check the file path:")
    print(input_file)

    exit()


# ============================================================
# 3. LOAD DATASET
# ============================================================

df = pd.read_csv(input_file)


print("=" * 70)
print("CROP YIELD DATASET - NUMERICAL PREPROCESSING")
print("=" * 70)


print("\nOriginal Dataset:")
print("-" * 70)

print(df.head())


print("\nOriginal Dataset Shape:")
print(df.shape)


print("\nData Types:")
print("-" * 70)

print(df.dtypes)


print("\nMissing Values:")
print("-" * 70)

print(df.isnull().sum())


print(
    "\nDuplicate Records:",
    df.duplicated().sum()
)


# ============================================================
# 4. CREATE COPY
# ============================================================

data = df.copy()


# ============================================================
# 5. REMOVE DUPLICATE RECORDS
# ============================================================

duplicate_count = data.duplicated().sum()

data = data.drop_duplicates()


print("\n" + "=" * 70)
print("DUPLICATE RECORD REMOVAL")
print("=" * 70)

print(
    "Duplicate Records Removed:",
    duplicate_count
)

print(
    "Dataset Shape After Removing Duplicates:",
    data.shape
)


# ============================================================
# 6. IDENTIFY NUMERICAL COLUMNS
# ============================================================

numerical_columns = (
    data
    .select_dtypes(include=["int64", "float64"])
    .columns
    .tolist()
)


print("\n" + "=" * 70)
print("NUMERICAL COLUMNS")
print("=" * 70)

print(numerical_columns)


# ============================================================
# 7. IDENTIFY CATEGORICAL COLUMNS
# ============================================================

categorical_columns = (
    data
    .select_dtypes(include=["object", "string", "category"])
    .columns
    .tolist()
)


print("\n" + "=" * 70)
print("CATEGORICAL COLUMNS")
print("=" * 70)

print(categorical_columns)


# ============================================================
# 8. HANDLE MISSING NUMERICAL VALUES
# ============================================================

print("\n" + "=" * 70)
print("NUMERICAL MISSING VALUE HANDLING")
print("=" * 70)

for column in numerical_columns:

    missing_count = data[column].isnull().sum()

    if missing_count > 0:

        mean_value = data[column].mean()

        data[column] = data[column].fillna(
            mean_value
        )

        print(
            f"{column}: "
            f"{missing_count} missing values "
            f"filled with mean = {mean_value}"
        )


# ============================================================
# 9. HANDLE MISSING CATEGORICAL VALUES
# ============================================================

print("\n" + "=" * 70)
print("CATEGORICAL MISSING VALUE HANDLING")
print("=" * 70)

for column in categorical_columns:

    missing_count = data[column].isnull().sum()

    if missing_count > 0:

        mode_values = data[column].mode()

        if len(mode_values) > 0:

            mode_value = mode_values.iloc[0]

            data[column] = data[column].fillna(
                mode_value
            )

            print(
                f"{column}: "
                f"{missing_count} missing values "
                f"filled with mode = {mode_value}"
            )


# ============================================================
# 10. REMOVE LEADING AND TRAILING SPACES
# ============================================================

for column in categorical_columns:

    data[column] = (
        data[column]
        .astype(str)
        .str.strip()
    )


print("\nLeading and trailing spaces removed.")


# ============================================================
# 11. CHECK NUMERICAL COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("NUMERICAL COLUMNS USED FOR SCALING")
print("=" * 70)

print(numerical_columns)


# ============================================================
# 12. STANDARDIZATION
# ============================================================
#
# Formula:
#
# Z = (X - Mean) / Standard Deviation
#
# Mean approximately becomes 0
# Standard deviation approximately becomes 1
#
# ============================================================

standard_scaler = StandardScaler()

standardized_values = (
    standard_scaler.fit_transform(
        data[numerical_columns]
    )
)


for i, column in enumerate(numerical_columns):

    data[
        column + "_Standardized"
    ] = standardized_values[:, i]


print("\nStandardization completed.")


# ============================================================
# 13. MIN-MAX SCALING
# ============================================================
#
# Formula:
#
# X_scaled =
# (X - X_min) / (X_max - X_min)
#
# Values are generally between 0 and 1.
#
# ============================================================

minmax_scaler = MinMaxScaler()

scaled_values = (
    minmax_scaler.fit_transform(
        data[numerical_columns]
    )
)


for i, column in enumerate(numerical_columns):

    data[
        column + "_Scaled"
    ] = scaled_values[:, i]


print("Min-Max Scaling completed.")


# ============================================================
# 14. L2 NORMALIZATION
# ============================================================
#
# Normalization scales each row so that
# its L2 norm becomes 1.
#
# ============================================================

normalizer = Normalizer(norm="l2")

normalized_values = (
    normalizer.fit_transform(
        data[numerical_columns]
    )
)


for i, column in enumerate(numerical_columns):

    data[
        column + "_Normalized"
    ] = normalized_values[:, i]


print("L2 Normalization completed.")


# ============================================================
# 15. DISPLAY PREPROCESSED DATASET
# ============================================================

print("\n" + "=" * 70)
print("PREPROCESSED DATASET")
print("=" * 70)

print(data.head())


print(
    "\nFinal Dataset Shape:",
    data.shape
)


# ============================================================
# 16. DATASET INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("DATASET INFORMATION")
print("=" * 70)

data.info()


# ============================================================
# 17. MISSING VALUES AFTER PREPROCESSING
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUES AFTER PREPROCESSING")
print("=" * 70)

missing_after = data.isnull().sum()

print(missing_after)

print(
    "\nTotal Missing Values:",
    missing_after.sum()
)


# ============================================================
# 18. DUPLICATES AFTER PREPROCESSING
# ============================================================

print("\n" + "=" * 70)
print("DUPLICATES AFTER PREPROCESSING")
print("=" * 70)

print(
    "Duplicate Records:",
    data.duplicated().sum()
)


# ============================================================
# 19. CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    output_folder,
    exist_ok=True
)


# ============================================================
# 20. SAVE PREPROCESSED DATASET
# ============================================================

data.to_csv(
    output_file,
    index=False
)


print("\n" + "=" * 70)
print("DATASET SAVED SUCCESSFULLY")
print("=" * 70)

print(
    "Output File:",
    output_file
)


# ============================================================
# 21. DISPLAY HISTOGRAMS
# ============================================================

print("\nGenerating histograms...")


processed_df = pd.read_csv(
    output_file
)


processed_df.hist(
    figsize=(15, 12),
    bins=10,
    edgecolor="black"
)


plt.suptitle(
    "Histogram of Preprocessed Crop Yield Dataset"
)

plt.tight_layout()

plt.show()

plt.close()


# ============================================================
# 22. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("PROGRAM COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    "\nOriginal Dataset Shape:",
    df.shape
)

print(
    "Final Dataset Shape:",
    data.shape
)

print(
    "Duplicate Records Removed:",
    duplicate_count
)

print(
    "Total Missing Values After Processing:",
    missing_after.sum()
)

print(
    "\nOutput:"
)

print(
    "crop_yield_minmax_standard_normalized.csv"
)

print("=" * 70)