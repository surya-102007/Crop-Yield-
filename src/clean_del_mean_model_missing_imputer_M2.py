# ============================================================
# CROP YIELD PREDICTION DATASET
# HANDLING MISSING VALUES
#
# Techniques:
# 1. Deletion
# 2. Mean Imputation
# 3. Median Imputation
# 4. Model-Based Imputation
# 5. Missing Indicator Features
#
# Original dataset is NOT modified.
# All results are stored in ONE CSV file.
# ============================================================


import os
import pandas as pd


# ============================================================
# 1. FILE PATHS
# ============================================================

input_file = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")

output_file = os.path.join(BASE_DIR, "dataset", "crop_yield_clean_del_mean_model.csv")


# ============================================================
# 2. READ DATASET
# ============================================================

if not os.path.exists(input_file):

    print("ERROR: Dataset file not found.")
    print("Check the following path:")
    print(input_file)

    exit()


df = pd.read_csv(input_file)


print("=" * 70)
print("ORIGINAL CROP YIELD DATASET")
print("=" * 70)

print("\nFirst 5 Records:")
print(df.head())


print("\nDataset Shape:")
print(df.shape)


print("\nColumn Names:")
print(df.columns.tolist())


# ============================================================
# 3. CHECK MISSING VALUES
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUES IN ORIGINAL DATASET")
print("=" * 70)

print(df.isnull().sum())


print("\nTotal Missing Values:")
print(df.isnull().sum().sum())


# ============================================================
# 4. CREATE COPY
# ============================================================

# Original dataset is never modified.

df_original = df.copy()


# ============================================================
# 5. IDENTIFY NUMERICAL COLUMNS
# ============================================================

numeric_columns = (
    df_original
    .select_dtypes(include="number")
    .columns
    .tolist()
)


print("\n" + "=" * 70)
print("NUMERICAL COLUMNS")
print("=" * 70)

print(numeric_columns)


# ============================================================
# 6. IDENTIFY CATEGORICAL COLUMNS
# ============================================================

categorical_columns = (
    df_original
    .select_dtypes(exclude="number")
    .columns
    .tolist()
)


print("\n" + "=" * 70)
print("CATEGORICAL COLUMNS")
print("=" * 70)

print(categorical_columns)


# ============================================================
# METHOD 1: DELETION
# ============================================================

# Rows containing at least one missing value are removed.

df_deletion = df_original.dropna().copy()


print("\n" + "=" * 70)
print("1. DELETION")
print("=" * 70)

print("Original rows:",
      len(df_original))

print("Rows after deletion:",
      len(df_deletion))

print("Rows deleted:",
      len(df_original) - len(df_deletion))


# ============================================================
# CREATE DELETION INDICATOR
# ============================================================

# 1 = row contains at least one missing value
# 0 = row contains no missing value

deletion_indicator = (
    df_original.isnull()
    .any(axis=1)
    .astype(int)
)


# ============================================================
# METHOD 2: MEAN IMPUTATION
# ============================================================

df_mean = df_original.copy()


print("\n" + "=" * 70)
print("2. MEAN IMPUTATION")
print("=" * 70)


for column in numeric_columns:

    if df_mean[column].isnull().any():

        mean_value = df_mean[column].mean()

        df_mean[column] = (
            df_mean[column]
            .fillna(mean_value)
        )

        print(
            "Mean used for",
            column,
            "=",
            mean_value
        )


# ============================================================
# METHOD 3: MEDIAN IMPUTATION
# ============================================================

df_median = df_original.copy()


print("\n" + "=" * 70)
print("3. MEDIAN IMPUTATION")
print("=" * 70)


for column in numeric_columns:

    if df_median[column].isnull().any():

        median_value = (
            df_median[column]
            .median()
        )

        df_median[column] = (
            df_median[column]
            .fillna(median_value)
        )

        print(
            "Median used for",
            column,
            "=",
            median_value
        )


# ============================================================
# METHOD 4: MODEL-BASED IMPUTATION
# ============================================================

# A simple linear regression calculation is performed
# using Pandas operations.
#
# For every numerical column containing missing values,
# another numerical column is selected as predictor.
#
# Formula:
#
#       y = slope * x + intercept
#
# Missing y values are estimated from x.

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



df_model = df_original.copy()


print("\n" + "=" * 70)
print("4. MODEL-BASED IMPUTATION")
print("=" * 70)


if len(numeric_columns) >= 2:

    for target_column in numeric_columns:

        # Continue if target column has no missing values

        if not df_model[target_column].isnull().any():

            continue


        # ----------------------------------------------------
        # Select predictor column
        # ----------------------------------------------------

        predictor_column = None


        for column in numeric_columns:

            if column == target_column:

                continue


            # Predictor should contain enough
            # non-missing values.

            if (
                df_model[column]
                .notnull()
                .sum()
                >= 2
            ):

                predictor_column = column

                break


        # If predictor is not available

        if predictor_column is None:

            continue


        # ----------------------------------------------------
        # Training data
        # ----------------------------------------------------

        training_data = df_model[
            df_model[target_column].notnull()
            &
            df_model[predictor_column].notnull()
        ].copy()


        # At least two records are required

        if len(training_data) < 2:

            continue


        x = training_data[predictor_column]

        y = training_data[target_column]


        # ----------------------------------------------------
        # Calculate means
        # ----------------------------------------------------

        x_mean = x.mean()

        y_mean = y.mean()


        # ----------------------------------------------------
        # Calculate numerator
        # ----------------------------------------------------

        numerator = (
            (x - x_mean)
            *
            (y - y_mean)
        ).sum()


        # ----------------------------------------------------
        # Calculate denominator
        # ----------------------------------------------------

        denominator = (
            (x - x_mean) ** 2
        ).sum()


        # Avoid division by zero

        if denominator == 0:

            continue


        # ----------------------------------------------------
        # Calculate slope
        # ----------------------------------------------------

        slope = (
            numerator
            /
            denominator
        )


        # ----------------------------------------------------
        # Calculate intercept
        # ----------------------------------------------------

        intercept = (
            y_mean
            -
            (slope * x_mean)
        )


        # ----------------------------------------------------
        # Find missing target values
        # ----------------------------------------------------

        missing_rows = df_model[
            df_model[target_column].isnull()
            &
            df_model[predictor_column].notnull()
        ].copy()


        # ----------------------------------------------------
        # Predict missing values
        # ----------------------------------------------------

        if len(missing_rows) > 0:

            predicted_values = (
                slope
                *
                missing_rows[predictor_column]
                +
                intercept
            )


            df_model.loc[
                missing_rows.index,
                target_column
            ] = predicted_values


            print("\nTarget Column:",
                  target_column)

            print(
                "Predictor Column:",
                predictor_column
            )

            print(
                "Slope:",
                slope
            )

            print(
                "Intercept:",
                intercept
            )

            print(
                "Number of Values Predicted:",
                len(missing_rows)
            )


# ============================================================
# FALLBACK FOR REMAINING NUMERICAL MISSING VALUES
# ============================================================

# If model-based imputation cannot calculate a value,
# median is used as a fallback.

for column in numeric_columns:

    if df_model[column].isnull().any():

        median_value = (
            df_model[column]
            .median()
        )

        df_model[column] = (
            df_model[column]
            .fillna(median_value)
        )


# ============================================================
# HANDLE CATEGORICAL MISSING VALUES
# ============================================================

# Categorical columns are filled using mode.
#
# This is required because mean/median/model
# calculations are applicable to numerical columns.


for column in categorical_columns:

    if df_model[column].isnull().any():

        mode_values = (
            df_model[column]
            .mode()
        )


        if len(mode_values) > 0:

            df_model[column] = (
                df_model[column]
                .fillna(mode_values.iloc[0])
            )


# ============================================================
# METHOD 5: MISSING INDICATOR FEATURES
# ============================================================

print("\n" + "=" * 70)
print("5. MISSING INDICATOR FEATURES")
print("=" * 70)


df_indicator = df_original.copy()


# Create an indicator column for every original column.

for column in df_original.columns:

    indicator_column = (
        column + "_Missing"
    )


    df_indicator[indicator_column] = (
        df_original[column]
        .isnull()
        .astype(int)
    )


print("\nMissing Indicator Features Created.")


# ============================================================
# CREATE FINAL OUTPUT DATAFRAME
# ============================================================

final_result = df_original.copy()


# ============================================================
# A. DELETION INDICATOR
# ============================================================

final_result[
    "Deletion_Row_Removed"
] = deletion_indicator


# ============================================================
# B. MEAN-IMPUTED VALUES
# ============================================================

for column in numeric_columns:

    final_result[
        column + "_Mean_Imputed"
    ] = df_mean[column]


# ============================================================
# C. MEDIAN-IMPUTED VALUES
# ============================================================

for column in numeric_columns:

    final_result[
        column + "_Median_Imputed"
    ] = df_median[column]


# ============================================================
# D. MODEL-IMPUTED VALUES
# ============================================================

for column in numeric_columns:

    final_result[
        column + "_Model_Imputed"
    ] = df_model[column]


# ============================================================
# E. MISSING INDICATORS
# ============================================================

for column in df_original.columns:

    final_result[
        column + "_Missing"
    ] = (
        df_original[column]
        .isnull()
        .astype(int)
    )


# ============================================================
# CHECK FINAL DATASET
# ============================================================

print("\n" + "=" * 70)
print("FINAL PREPROCESSING RESULT")
print("=" * 70)


print("\nFinal Dataset Shape:")
print(final_result.shape)


print("\nMissing Values in Final Dataset:")

print(
    final_result.isnull().sum()
)


print("\nTotal Missing Values After Processing:")

print(
    final_result.isnull()
    .sum()
    .sum()
)


# ============================================================
# SAVE FINAL RESULT
# ============================================================

output_folder = os.path.dirname(
    output_file
)

os.makedirs(
    output_folder,
    exist_ok=True
)


final_result.to_csv(
    output_file,
    index=False
)


# ============================================================
# FINAL STATUS
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUE PREPROCESSING COMPLETED")
print("=" * 70)

print("\nOriginal Dataset is NOT Modified.")

print(
    "\nFinal Dataset Saved Successfully."
)

print(
    "\nOutput File:"
)

print(output_file)

print(
    "\nFinal Dataset Shape:",
    final_result.shape
)

print("\n" + "=" * 70)