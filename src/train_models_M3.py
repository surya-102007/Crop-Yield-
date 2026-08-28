# ============================================================
# CROP YIELD PREDICTION SYSTEM
# MODEL TRAINING - M3
# ============================================================

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# Get project root directory
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

# Dataset folder
DATASET_FOLDER = os.path.join(
    BASE_DIR,
    "dataset"
)

# Models folder
MODEL_FOLDER = os.path.join(
    BASE_DIR,
    "models"
)


# ============================================================
# 2. INPUT DATASET
# ============================================================

# IMPORTANT:
# M3 uses the FINAL PREPROCESSED DATASET.
#
# DO NOT use:
# Crop_Yield_Prediction.Raw.csv
#
# because the raw dataset can contain text values such as
# "Groundnut", "Rice", "Wheat", etc.

input_file = os.path.join(
    DATASET_FOLDER,
    "crop_yield_final_preprocess.csv"
)


# ============================================================
# 3. CREATE MODEL DIRECTORY
# ============================================================

os.makedirs(
    MODEL_FOLDER,
    exist_ok=True
)


# ============================================================
# 4. START PROGRAM
# ============================================================

print("\n")
print("=" * 75)
print("        CROP YIELD PREDICTION SYSTEM")
print("              MODEL TRAINING - M3")
print("=" * 75)


# ============================================================
# 5. CHECK DATASET
# ============================================================

print("\nChecking input dataset...")

print(
    "\nDataset file:"
)

print(
    input_file
)


if not os.path.exists(input_file):

    print("\nERROR")
    print("-" * 75)

    print(
        "Final preprocessed dataset was not found."
    )

    print(
        "\nExpected file:"
    )

    print(
        input_file
    )

    print(
        "\nPlease run:"
    )

    print(
        "final_preprocess_M2.py"
    )

    print(
        "\nThen run this file again."
    )

    raise SystemExit


print(
    "\n[OK] Final preprocessed dataset found."
)


# ============================================================
# 6. LOAD DATASET
# ============================================================

print("\n")
print("=" * 75)
print("LOADING DATASET")
print("=" * 75)

df = pd.read_csv(
    input_file
)

print(
    "\n[OK] Dataset loaded successfully."
)

print(
    "\nDataset Shape:",
    df.shape
)


# ============================================================
# 7. DISPLAY FIRST RECORDS
# ============================================================

print("\nFirst 5 records:")
print(
    df.head()
)


# ============================================================
# 8. DISPLAY COLUMN INFORMATION
# ============================================================

print("\n")
print("=" * 75)
print("DATASET COLUMNS")
print("=" * 75)

print(
    "\nTotal Columns:",
    len(df.columns)
)

for number, column in enumerate(
    df.columns,
    start=1
):

    print(
        number,
        ".",
        column
    )


# ============================================================
# 9. DISPLAY DATA TYPES
# ============================================================

print("\n")
print("=" * 75)
print("DATA TYPES")
print("=" * 75)

print(
    df.dtypes
)


# ============================================================
# 10. FIND TARGET COLUMN
# ============================================================

print("\n")
print("=" * 75)
print("IDENTIFYING TARGET COLUMN")
print("=" * 75)


# Possible target names
possible_targets = [

    "Yield",
    "yield",

    "Crop_Yield",
    "crop_yield",

    "Yield_ton_per_hectare",
    "yield_ton_per_hectare",

    "Yield_Ton_Per_Hectare",

    "Production",
    "production",

    "Crop Yield",
    "Crop Yield (tonnes/ha)"

]


target_column = None


# Search automatically
for column in possible_targets:

    if column in df.columns:

        target_column = column

        break


# ============================================================
# 11. TARGET COLUMN NOT FOUND
# ============================================================

if target_column is None:

    print(
        "\nERROR: Target column could not be detected."
    )

    print(
        "\nAvailable columns are:"
    )

    for column in df.columns:

        print(
            " -",
            column
        )

    print(
        "\nPlease check your dataset and set the correct "
        "target column in train_models_M3.py."
    )

    raise SystemExit


print(
    "\n[OK] Target column detected:"
)

print(
    target_column
)


# ============================================================
# 12. TARGET INFORMATION
# ============================================================

print("\n")
print("=" * 75)
print("TARGET INFORMATION")
print("=" * 75)

print(
    "\nTarget Column:",
    target_column
)

print(
    "\nTarget Data Type:",
    df[target_column].dtype
)

print(
    "\nTarget Missing Values:",
    df[target_column].isnull().sum()
)


# ============================================================
# 13. REMOVE MISSING TARGET ROWS
# ============================================================

before_rows = len(df)


df = df.dropna(
    subset=[target_column]
).copy()


after_rows = len(df)


removed_rows = (
    before_rows -
    after_rows
)


print(
    "\nRows removed because target was missing:",
    removed_rows
)


# ============================================================
# 14. SEPARATE FEATURES AND TARGET
# ============================================================

print("\n")
print("=" * 75)
print("SEPARATING FEATURES AND TARGET")
print("=" * 75)


cols_to_drop = [target_column]
if "Production" in df.columns:
    cols_to_drop.append("Production")

X = df.drop(
    columns=cols_to_drop
)


y = df[target_column]


print(
    "\nNumber of feature columns:",
    X.shape[1]
)

print(
    "Number of records:",
    X.shape[0]
)


# ============================================================
# 15. CHECK TARGET TYPE
# ============================================================

print(
    "\nTarget type:",
    y.dtype
)


# Crop yield prediction is a regression problem.
# Therefore the target should be numerical.

if not pd.api.types.is_numeric_dtype(y):

    print("\n")
    print("=" * 75)
    print("TARGET COLUMN ERROR")
    print("=" * 75)

    print(
        "\nThe selected target column is NOT numerical."
    )

    print(
        "\nTarget column:",
        target_column
    )

    print(
        "\nUnique values:"
    )

    print(
        y.unique()[:20]
    )

    print(
        "\nCrop Yield Prediction requires a numerical "
        "target value."
    )

    raise SystemExit


# ============================================================
# 16. CHECK FEATURE TYPES
# ============================================================

print("\n")
print("=" * 75)
print("ANALYSING FEATURE TYPES")
print("=" * 75)


numeric_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()


categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()


print(
    "\nNumerical Features:",
    len(numeric_columns)
)

print(
    "Categorical Features:",
    len(categorical_columns)
)


# ============================================================
# 17. DISPLAY CATEGORICAL FEATURES
# ============================================================

if len(categorical_columns) > 0:

    print(
        "\nCategorical columns found:"
    )

    for column in categorical_columns:

        print(
            " -",
            column
        )

else:

    print(
        "\n[OK] No categorical feature columns found."
    )


# ============================================================
# 18. ENCODE REMAINING CATEGORICAL FEATURES
# ============================================================

if len(categorical_columns) > 0:

    print("\n")
    print("=" * 75)
    print("ENCODING CATEGORICAL FEATURES")
    print("=" * 75)

    print(
        "\nText/categorical values were found in the "
        "final dataset."
    )

    print(
        "\nExample values:"
    )

    for column in categorical_columns:

        print(
            f"\n{column}:"
        )

        print(
            X[column].dropna().unique()[:10]
        )


    print(
        "\nApplying One-Hot Encoding..."
    )


    X = pd.get_dummies(
        X,
        columns=categorical_columns,
        drop_first=False,
        dtype=int
    )


    print(
        "[OK] One-Hot Encoding completed."
    )

else:

    print(
        "\n[OK] All feature columns are already numerical."
    )


# ============================================================
# 19. CHECK MISSING FEATURE VALUES
# ============================================================

print("\n")
print("=" * 75)
print("CHECKING MISSING FEATURE VALUES")
print("=" * 75)


total_missing = X.isnull().sum().sum()


print(
    "\nTotal missing feature values:",
    total_missing
)


# ============================================================
# 20. HANDLE REMAINING MISSING VALUES
# ============================================================

if total_missing > 0:

    print(
        "\nMissing values detected."
    )

    print(
        "Filling missing numerical values using median."
    )


    X = X.fillna(
        X.median(
            numeric_only=True
        )
    )


    # Final safety replacement
    X = X.fillna(0)


    print(
        "[OK] Missing values handled."
    )

else:

    print(
        "\n[OK] No missing feature values found."
    )


# ============================================================
# 21. FINAL NUMERIC CHECK
# ============================================================

print("\n")
print("=" * 75)
print("FINAL FEATURE VALIDATION")
print("=" * 75)


non_numeric_columns = X.select_dtypes(
    exclude=["number"]
).columns.tolist()


if len(non_numeric_columns) > 0:

    print(
        "\nERROR:"
    )

    print(
        "The following columns are still non-numeric:"
    )

    for column in non_numeric_columns:

        print(
            " -",
            column
        )

    print(
        "\nModel training stopped."
    )

    raise SystemExit


print(
    "\n[OK] All feature columns are numerical."
)


# ============================================================
# 22. FINAL DATASET INFORMATION
# ============================================================

print("\n")
print("=" * 75)
print("FINAL TRAINING DATA")
print("=" * 75)


print(
    "\nRecords:",
    X.shape[0]
)

print(
    "Features:",
    X.shape[1]
)


print(
    "\nFinal Feature Columns:"
)


for number, column in enumerate(
    X.columns,
    start=1
):

    print(
        number,
        ".",
        column
    )


# ============================================================
# 23. TRAIN-TEST SPLIT
# ============================================================

print("\n")
print("=" * 75)
print("TRAIN-TEST SPLIT")
print("=" * 75)


X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42
)


print(
    "\nTraining Samples:",
    X_train.shape[0]
)

print(
    "Testing Samples:",
    X_test.shape[0]
)

print(
    "\nTraining Percentage: 80%"
)

print(
    "Testing Percentage: 20%"
)


# ============================================================
# 24. DEFINE MACHINE LEARNING MODELS
# ============================================================

print("\n")
print("=" * 75)
print("DEFINING MACHINE LEARNING MODELS")
print("=" * 75)


models = {

    "linear_regression":

        LinearRegression(),


    "decision_tree":

        DecisionTreeRegressor(
            random_state=42
        ),


    "random_forest":

        RandomForestRegressor(

            n_estimators=100,

            random_state=42,

            n_jobs=-1

        ),


    "gradient_boosting":

        GradientBoostingRegressor(

            n_estimators=100,

            learning_rate=0.1,

            max_depth=3,

            random_state=42

        )

}


print(
    "\nModels selected:"
)


for model_name in models:

    print(
        "[OK]",
        model_name
    )


# ============================================================
# 25. TRAIN MODELS
# ============================================================

print("\n")
print("=" * 75)
print("MODEL TRAINING")
print("=" * 75)


trained_models = {}


for model_name, model in models.items():

    print(
        f"\nTraining {model_name}..."
    )


    try:

        model.fit(
            X_train,
            y_train
        )


        trained_models[
            model_name
        ] = model


        print(
            f"[OK] {model_name} training completed."
        )


    except Exception as error:

        print(
            f"✗ Error while training {model_name}:"
        )

        print(
            error
        )

        raise


# ============================================================
# 26. SAVE TRAINED MODELS
# ============================================================

print("\n")
print("=" * 75)
print("SAVING TRAINED MODELS")
print("=" * 75)


for model_name, model in trained_models.items():

    model_path = os.path.join(

        MODEL_FOLDER,

        model_name + ".pkl"

    )


    joblib.dump(

        model,

        model_path

    )


    print(
        "\n[OK] Saved:",
        model_path
    )


# ============================================================
# 27. SAVE FEATURE INFORMATION
# ============================================================

feature_information = {

    "feature_columns":
        X.columns.tolist(),

    "target_column":
        target_column,

    "number_of_features":
        X.shape[1]

}


feature_information_path = os.path.join(

    MODEL_FOLDER,

    "feature_information.pkl"

)


joblib.dump(

    feature_information,

    feature_information_path

)


print(
    "\n[OK] Feature information saved:"
)

print(
    feature_information_path
)


# ============================================================
# 28. SAVE TRAIN-TEST DATA
# ============================================================

train_test_data = {

    "X_train":
        X_train,

    "X_test":
        X_test,

    "y_train":
        y_train,

    "y_test":
        y_test

}


train_test_path = os.path.join(

    MODEL_FOLDER,

    "train_test_data.pkl"

)


joblib.dump(

    train_test_data,

    train_test_path

)


print(
    "\n[OK] Train-test data saved:"
)

print(
    train_test_path
)


# ============================================================
# 29. SAVE FINAL TRAINING FEATURES
# ============================================================

training_features_path = os.path.join(

    MODEL_FOLDER,

    "training_features.csv"

)


X.to_csv(

    training_features_path,

    index=False

)


print(
    "\n[OK] Training feature dataset saved:"
)

print(
    training_features_path
)


# ============================================================
# 30. SAVE TARGET INFORMATION
# ============================================================

target_information = pd.DataFrame({

    "Target_Column": [
        target_column
    ],

    "Target_Data_Type": [
        str(y.dtype)
    ],

    "Number_of_Records": [
        len(y)
    ],

    "Minimum_Yield": [
        y.min()
    ],

    "Maximum_Yield": [
        y.max()
    ],

    "Mean_Yield": [
        y.mean()
    ],

    "Median_Yield": [
        y.median()
    ]

})


target_information_path = os.path.join(

    MODEL_FOLDER,

    "target_information.csv"

)


target_information.to_csv(

    target_information_path,

    index=False

)


print(
    "\n[OK] Target information saved:"
)

print(
    target_information_path
)


# ============================================================
# 31. DISPLAY TRAINED MODELS
# ============================================================

print("\n")
print("=" * 75)
print("TRAINED MODELS")
print("=" * 75)


for model_name in trained_models:

    print(
        "[OK]",
        model_name
    )


# ============================================================
# 32. DISPLAY MODEL FILES
# ============================================================

print("\n")
print("=" * 75)
print("MODEL FILES")
print("=" * 75)


for model_name in trained_models:

    model_file = os.path.join(

        MODEL_FOLDER,

        model_name + ".pkl"

    )

    print(
        "\n[OK]",
        os.path.basename(model_file)
    )


print(
    "\n[OK] feature_information.pkl"
)

print(
    "[OK] train_test_data.pkl"
)

print(
    "[OK] training_features.csv"
)

print(
    "[OK] target_information.csv"
)


# ============================================================
# 33. FINAL STATUS
# ============================================================

print("\n")
print("=" * 75)
print("       MODEL TRAINING COMPLETED SUCCESSFULLY")
print("=" * 75)


print(
    "\nTarget Variable:"
)

print(
    target_column
)


print(
    "\nTotal Records:"
)

print(
    len(X)
)


print(
    "\nTotal Features:"
)

print(
    X.shape[1]
)


print(
    "\nTraining Samples:"
)

print(
    len(X_train)
)


print(
    "\nTesting Samples:"
)

print(
    len(X_test)
)


print(
    "\nModels Trained:"
)


for model_name in trained_models:

    print(
        "[OK]",
        model_name
    )


print(
    "\nModel Directory:"
)

print(
    MODEL_FOLDER
)


print("\n")
print("=" * 75)
print("NEXT STEP")
print("=" * 75)


print(
    "\nRun:"
)

print(
    "evaluate_models_M3.py"
)


print("=" * 75)