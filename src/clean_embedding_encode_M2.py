import os
# ==========================================================
# CROP YIELD PREDICTION DATASET
# DATA CLEANING + EMBEDDING ENCODING
#
# Numerical Missing Values   -> Median
# Categorical Missing Values -> Mode
# Categorical Columns        -> 3-D Embedding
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

output_file = os.path.join(BASE_DIR, "dataset", "crop_yield_embedding_encode.csv")


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

df = pd.read_csv(input_file)

print("=" * 70)
print("CROP YIELD DATASET - EMBEDDING ENCODING")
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
# 11. CREATE EMBEDDINGS
# ==========================================================

print("\n" + "=" * 70)
print("EMBEDDING ENCODING")
print("=" * 70)


# Embedding dimension

embedding_size = 3


# DataFrame to store all embeddings

embedding_output = pd.DataFrame()


# Process every categorical column

for col in cat_cols:

    print(
        "\nCreating embedding for:",
        col
    )


    # Get unique categories

    categories = data[col].unique()


    print(
        "Number of Categories:",
        len(categories)
    )


    # Create embedding dictionary

    embedding_matrix = {}


    # Assign a 3-dimensional vector
    # to each category

    for index, category in enumerate(categories):

        vector = np.zeros(
            embedding_size
        )


        # One-hot style position assignment

        vector[
            index % embedding_size
        ] = 1


        embedding_matrix[
            category
        ] = vector


    # Convert categories into embeddings

    embeddings = data[col].map(
        embedding_matrix
    )


    # Convert embeddings to DataFrame

    embedding_df = pd.DataFrame(
        embeddings.tolist(),
        columns=[
            f"{col}_Embedding_1",
            f"{col}_Embedding_2",
            f"{col}_Embedding_3"
        ]
    )


    # Add embeddings to final embedding DataFrame

    embedding_output = pd.concat(
        [
            embedding_output,
            embedding_df
        ],
        axis=1
    )


# ==========================================================
# 12. COMBINE NUMERICAL FEATURES
#     WITH EMBEDDING FEATURES
# ==========================================================

numeric_df = (
    data[num_cols]
    .reset_index(drop=True)
)

embedding_output = (
    embedding_output
    .reset_index(drop=True)
)


final_output = pd.concat(
    [
        numeric_df,
        embedding_output
    ],
    axis=1
)


# ==========================================================
# 13. DISPLAY EMBEDDING COLUMNS
# ==========================================================

print("\n" + "=" * 70)
print("EMBEDDING COLUMNS")
print("=" * 70)

print(
    embedding_output.columns.tolist()
)


# ==========================================================
# 14. DISPLAY FINAL DATASET
# ==========================================================

print("\n" + "=" * 70)
print("FINAL EMBEDDING DATASET")
print("=" * 70)

print(final_output.head())


print(
    "\nFinal Dataset Shape:",
    final_output.shape
)


# ==========================================================
# 15. CHECK MISSING VALUES AFTER PROCESSING
# ==========================================================

print("\n" + "=" * 70)
print("MISSING VALUES AFTER EMBEDDING ENCODING")
print("=" * 70)

missing_after = final_output.isnull().sum()

print(missing_after)

print(
    "\nTotal Missing Values After Cleaning:",
    missing_after.sum()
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
print("EMBEDDING ENCODING COMPLETED SUCCESSFULLY")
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