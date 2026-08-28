import os
# ============================================================
# CROP YIELD PREDICTION
# FINAL DATA PREPROCESSING - M2
# ============================================================

import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# ============================================================
# 1. FILE PATHS
# ============================================================

input_file = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")

output_file = os.path.join(BASE_DIR, "dataset", "crop_yield_final_preprocess.csv")


# ============================================================
# 2. LOAD ORIGINAL DATASET
# ============================================================

df = pd.read_csv(input_file)

# Keep original dataset unchanged
processed_df = df.copy()


print("=" * 70)
print("CROP YIELD PREDICTION - FINAL PREPROCESSING")
print("=" * 70)

print("\nOriginal Dataset Shape:")
print(processed_df.shape)


# ============================================================
# 3. DISPLAY ORIGINAL DATASET INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("ORIGINAL DATASET INFORMATION")
print("=" * 70)

print("\nFirst 5 Records:")
print(processed_df.head())

print("\nColumn Names:")
print(processed_df.columns.tolist())

print("\nData Types:")
print(processed_df.dtypes)

print("\nMissing Values:")
print(processed_df.isnull().sum())

print(
    "\nDuplicate Records:",
    processed_df.duplicated().sum()
)


# ============================================================
# 4. REMOVE DUPLICATE RECORDS
# ============================================================

duplicate_count = processed_df.duplicated().sum()

processed_df = processed_df.drop_duplicates()


print("\n" + "=" * 70)
print("DUPLICATE REMOVAL")
print("=" * 70)

print(
    "Duplicate Records Removed:",
    duplicate_count
)

print(
    "Shape After Duplicate Removal:",
    processed_df.shape
)


# ============================================================
# 5. IDENTIFY NUMERICAL AND CATEGORICAL COLUMNS
# ============================================================

numeric_cols = (
    processed_df
    .select_dtypes(include=np.number)
    .columns
    .tolist()
)

categorical_cols = (
    processed_df
    .select_dtypes(include="object")
    .columns
    .tolist()
)


print("\n" + "=" * 70)
print("COLUMN IDENTIFICATION")
print("=" * 70)

print("\nNumerical Columns:")
print(numeric_cols)

print("\nCategorical Columns:")
print(categorical_cols)


# ============================================================
# 6. HANDLE MISSING NUMERICAL VALUES
# ============================================================
#
# Median is used because it is less affected by extreme
# values/outliers than the mean.
#
# ============================================================

print("\n" + "=" * 70)
print("NUMERICAL MISSING VALUE HANDLING")
print("=" * 70)

for col in numeric_cols:

    missing_count = processed_df[col].isnull().sum()

    if missing_count > 0:

        median_value = processed_df[col].median()

        processed_df[col] = processed_df[col].fillna(
            median_value
        )

        print(
            f"{col}: "
            f"{missing_count} missing values "
            f"filled using median = {median_value}"
        )


# ============================================================
# 7. HANDLE MISSING CATEGORICAL VALUES
# ============================================================
#
# Mode is used for categorical attributes.
#
# ============================================================

print("\n" + "=" * 70)
print("CATEGORICAL MISSING VALUE HANDLING")
print("=" * 70)

for col in categorical_cols:

    missing_count = processed_df[col].isnull().sum()

    if missing_count > 0:

        mode_values = processed_df[col].mode()

        if len(mode_values) > 0:

            mode_value = mode_values.iloc[0]

            processed_df[col] = processed_df[col].fillna(
                mode_value
            )

            print(
                f"{col}: "
                f"{missing_count} missing values "
                f"filled using mode = {mode_value}"
            )


# ============================================================
# 8. CLEAN CATEGORICAL TEXT
# ============================================================

print("\n" + "=" * 70)
print("TEXT DATA CLEANING")
print("=" * 70)

for col in categorical_cols:

    processed_df[col] = (
        processed_df[col]
        .astype(str)
        .str.strip()
        .str.lower()
    )

print("Leading/trailing spaces removed.")

print("Categorical values converted to lowercase.")


# ============================================================
# 9. LABEL ENCODING
# ============================================================
#
# Convert categorical columns into numerical values.
#
# Example:
#
# Crop:
# Rice  -> 0
# Wheat -> 1
# Maize -> 2
#
# ============================================================

print("\n" + "=" * 70)
print("LABEL ENCODING")
print("=" * 70)

label_encoders = {}

for col in categorical_cols:

    encoder = LabelEncoder()

    processed_df[col] = encoder.fit_transform(
        processed_df[col]
    )

    label_encoders[col] = encoder

    print(
        f"{col}: Label Encoding completed."
    )


# ============================================================
# 10. FEATURE SCALING
# ============================================================
#
# StandardScaler performs Z-score standardization:
#
# Z = (X - Mean) / Standard Deviation
#
# Numerical features are transformed so that they have
# approximately mean = 0 and standard deviation = 1.
#
# ============================================================

print("\n" + "=" * 70)
print("FEATURE SCALING")
print("=" * 70)

scaler = StandardScaler()

if len(numeric_cols) > 0:

    processed_df[numeric_cols] = (
        scaler.fit_transform(
            processed_df[numeric_cols]
        )
    )

    print(
        "Standardization completed for numerical columns."
    )

else:

    print(
        "No numerical columns available for scaling."
    )


# ============================================================
# 11. CHECK MISSING VALUES AFTER PREPROCESSING
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUES AFTER PREPROCESSING")
print("=" * 70)

missing_after = processed_df.isnull().sum()

print(missing_after)

print(
    "\nTotal Missing Values:",
    missing_after.sum()
)


# ============================================================
# 12. CHECK DUPLICATES AFTER PREPROCESSING
# ============================================================

print("\n" + "=" * 70)
print("DUPLICATES AFTER PREPROCESSING")
print("=" * 70)

print(
    "Duplicate Records:",
    processed_df.duplicated().sum()
)


# ============================================================
# 13. DISPLAY FINAL DATASET
# ============================================================

print("\n" + "=" * 70)
print("FINAL PREPROCESSED DATASET")
print("=" * 70)

print(processed_df.head())

print(
    "\nOriginal Dataset Shape :",
    df.shape
)

print(
    "Final Dataset Shape    :",
    processed_df.shape
)


# ============================================================
# 14. SAVE FINAL PREPROCESSED DATASET
# ============================================================

processed_df.to_csv(
    output_file,
    index=False
)

# ============================================================
# 14b. SAVE SCALER AND LABEL ENCODERS FOR INFERENCE
# ============================================================

import joblib
models_dir = os.path.join(BASE_DIR, "models")
os.makedirs(models_dir, exist_ok=True)

# Save scaler and label encoders
joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
joblib.dump(label_encoders, os.path.join(models_dir, "label_encoders.pkl"))

# Save preprocessing metadata
metadata = {
    "numeric_cols": numeric_cols,
    "categorical_cols": categorical_cols
}
joblib.dump(metadata, os.path.join(models_dir, "preprocessor_metadata.pkl"))


# ============================================================
# 15. FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("FINAL PREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    "\nOriginal dataset was NOT modified."
)

print(
    "Duplicate Records Removed:",
    duplicate_count
)

print(
    "Final Dataset Shape:",
    processed_df.shape
)

print(
    "Total Missing Values:",
    missing_after.sum()
)

print(
    "\nSaved File:"
)

print(
    "crop_yield_final_preprocess.csv"
)

print(
    "\nSaved At:"
)

print(output_file)

print(
    "\nSaved Preprocessors At:"
)
print(models_dir)

print("=" * 70)