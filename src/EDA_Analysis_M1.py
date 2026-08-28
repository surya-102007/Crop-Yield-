# ============================================================
# Crop Yield Prediction Project
# M1 - Exploratory Data Analysis (EDA)
# ============================================================

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



# ============================================================
# 1. Configuration
# ============================================================

DATASET_PATH = os.path.join(BASE_DIR, "dataset", "Crop_Yield_Prediction.Raw.csv")

OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs", "EDA_Analysis_Outputs")


# ============================================================
# 2. Create Output Directories
# ============================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

HISTOGRAM_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "Histograms"
)

BOXPLOT_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "Boxplots"
)

COUNTPLOT_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "Countplots"
)

SCATTERPLOT_FOLDER = os.path.join(
    OUTPUT_FOLDER,
    "Scatterplots"
)

os.makedirs(HISTOGRAM_FOLDER, exist_ok=True)
os.makedirs(BOXPLOT_FOLDER, exist_ok=True)
os.makedirs(COUNTPLOT_FOLDER, exist_ok=True)
os.makedirs(SCATTERPLOT_FOLDER, exist_ok=True)


# ============================================================
# 3. Plot Configuration
# ============================================================

sns.set(style="whitegrid")

plt.rcParams["figure.figsize"] = (8, 5)


# ============================================================
# 4. Load Dataset
# ============================================================

print("=" * 70)
print("CROP YIELD PREDICTION - EDA ANALYSIS")
print("=" * 70)

print("\nLoading Dataset...")

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully.")


# ============================================================
# 5. Basic Dataset Information
# ============================================================

print("\n" + "-" * 70)
print("1. FIRST FIVE RECORDS")
print("-" * 70)

print(df.head())


print("\n" + "-" * 70)
print("2. DATASET SHAPE")
print("-" * 70)

print("Rows    :", df.shape[0])
print("Columns :", df.shape[1])
print("Shape   :", df.shape)


print("\n" + "-" * 70)
print("3. COLUMN NAMES")
print("-" * 70)

print(df.columns.tolist())


print("\n" + "-" * 70)
print("4. DATA TYPES")
print("-" * 70)

print(df.dtypes)


print("\n" + "-" * 70)
print("5. DATASET INFORMATION")
print("-" * 70)

df.info()


# ============================================================
# 6. Missing Values
# ============================================================

print("\n" + "-" * 70)
print("6. MISSING VALUES")
print("-" * 70)

missing_values = df.isnull().sum()

print(missing_values)

total_missing = missing_values.sum()

print(
    "\nTotal Missing Values:",
    total_missing
)


# ============================================================
# 7. Duplicate Records
# ============================================================

print("\n" + "-" * 70)
print("7. DUPLICATE RECORDS")
print("-" * 70)

duplicate_count = df.duplicated().sum()

print(
    "Duplicate Rows:",
    duplicate_count
)


# ============================================================
# 8. Numerical Columns
# ============================================================

numeric_df = df.select_dtypes(
    include=np.number
)

numeric_cols = numeric_df.columns.tolist()

print("\n" + "-" * 70)
print("8. NUMERICAL COLUMNS")
print("-" * 70)

print(numeric_cols)

print(
    "\nNumber of Numerical Columns:",
    len(numeric_cols)
)


# ============================================================
# 9. Categorical Columns
# ============================================================

categorical_df = df.select_dtypes(
    include=["object", "category", "bool"]
)

categorical_cols = (
    categorical_df.columns.tolist()
)

print("\n" + "-" * 70)
print("9. CATEGORICAL COLUMNS")
print("-" * 70)

print(categorical_cols)

print(
    "\nNumber of Categorical Columns:",
    len(categorical_cols)
)


# ============================================================
# 10. Statistical Summary
# ============================================================

print("\n" + "-" * 70)
print("10. STATISTICAL SUMMARY")
print("-" * 70)

summary = df.describe(
    include="all"
)

print(summary)


summary_path = os.path.join(
    OUTPUT_FOLDER,
    "Statistical_Summary.csv"
)

summary.to_csv(
    summary_path
)

print(
    "\nStatistical summary saved to:"
)

print(summary_path)


# ============================================================
# 11. Correlation Matrix
# ============================================================

print("\n" + "-" * 70)
print("11. CORRELATION MATRIX")
print("-" * 70)

if len(numeric_cols) >= 2:

    correlation_matrix = numeric_df.corr()

    print(correlation_matrix)

    correlation_path = os.path.join(
        OUTPUT_FOLDER,
        "Correlation_Matrix.csv"
    )

    correlation_matrix.to_csv(
        correlation_path
    )

    print(
        "\nCorrelation matrix saved to:"
    )

    print(correlation_path)

else:

    correlation_matrix = None

    print(
        "Not enough numerical columns "
        "to calculate correlation."
    )


# ============================================================
# 12. Correlation Heatmap
# ============================================================

if correlation_matrix is not None:

    plt.figure(
        figsize=(12, 8)
    )

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        linewidths=0.5,
        fmt=".2f"
    )

    plt.title(
        "Correlation Matrix - Crop Yield Dataset"
    )

    plt.tight_layout()

    heatmap_path = os.path.join(
        OUTPUT_FOLDER,
        "Correlation_Heatmap.png"
    )

    plt.savefig(
        heatmap_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "\nCorrelation heatmap saved to:"
    )

    print(heatmap_path)


# ============================================================
# 13. Histograms - Numerical Features
# ============================================================

print("\n" + "-" * 70)
print("12. GENERATING HISTOGRAMS")
print("-" * 70)

for col in numeric_cols:

    plt.figure(
        figsize=(8, 5)
    )

    sns.histplot(
        data=df,
        x=col,
        bins=20,
        kde=True
    )

    plt.title(
        f"Histogram of {col}"
    )

    plt.xlabel(col)
    plt.ylabel("Frequency")

    plt.tight_layout()

    filename = (
        f"Histogram_{col}.png"
    )

    filepath = os.path.join(
        HISTOGRAM_FOLDER,
        filename
    )

    plt.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Saved:",
        filepath
    )


# ============================================================
# 14. Boxplots - Numerical Features
# ============================================================

print("\n" + "-" * 70)
print("13. GENERATING BOXPLOTS")
print("-" * 70)

for col in numeric_cols:

    plt.figure(
        figsize=(7, 5)
    )

    sns.boxplot(
        y=df[col]
    )

    plt.title(
        f"Boxplot of {col}"
    )

    plt.ylabel(col)

    plt.tight_layout()

    filename = (
        f"Boxplot_{col}.png"
    )

    filepath = os.path.join(
        BOXPLOT_FOLDER,
        filename
    )

    plt.savefig(
        filepath,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Saved:",
        filepath
    )


# ============================================================
# 15. Outlier Detection using IQR
# ============================================================

print("\n" + "-" * 70)
print("14. OUTLIER DETECTION")
print("-" * 70)

outlier_summary = []

for col in numeric_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = (
        Q1 - 1.5 * IQR
    )

    upper_limit = (
        Q3 + 1.5 * IQR
    )

    outliers = df[
        (df[col] < lower_limit)
        |
        (df[col] > upper_limit)
    ]

    outlier_count = len(outliers)

    outlier_percentage = (
        outlier_count
        / len(df)
        * 100
    )

    outlier_summary.append(
        {
            "Column": col,
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "Lower_Limit": lower_limit,
            "Upper_Limit": upper_limit,
            "Outlier_Count": outlier_count,
            "Outlier_Percentage":
                outlier_percentage
        }
    )

    print(
        f"{col}: "
        f"{outlier_count} outliers "
        f"({outlier_percentage:.2f}%)"
    )


outlier_df = pd.DataFrame(
    outlier_summary
)

outlier_path = os.path.join(
    OUTPUT_FOLDER,
    "Outlier_Summary.csv"
)

outlier_df.to_csv(
    outlier_path,
    index=False
)

print(
    "\nOutlier summary saved to:"
)

print(outlier_path)


# ============================================================
# 16. Count Plots - Categorical Features
# ============================================================

print("\n" + "-" * 70)
print("15. GENERATING COUNT PLOTS")
print("-" * 70)

for col in categorical_cols:

    # Limit very high-cardinality columns
    # to avoid unreadable plots.

    if df[col].nunique() <= 30:

        plt.figure(
            figsize=(10, 6)
        )

        sns.countplot(
            data=df,
            x=col
        )

        plt.title(
            f"Count Plot of {col}"
        )

        plt.xlabel(col)
        plt.ylabel("Count")

        plt.xticks(
            rotation=45,
            ha="right"
        )

        plt.tight_layout()

        filename = (
            f"Countplot_{col}.png"
        )

        filepath = os.path.join(
            COUNTPLOT_FOLDER,
            filename
        )

        plt.savefig(
            filepath,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            "Saved:",
            filepath
        )

    else:

        print(
            f"Skipped {col}: "
            "too many unique categories."
        )


# ============================================================
# 17. Pair Plot
# ============================================================

print("\n" + "-" * 70)
print("16. GENERATING PAIR PLOT")
print("-" * 70)

if len(numeric_cols) >= 2:

    # For large datasets, use a sample
    # to make the pair plot manageable.

    if len(df) > 5000:

        pairplot_data = numeric_df.sample(
            n=5000,
            random_state=42
        )

    else:

        pairplot_data = numeric_df.copy()

    pair_plot = sns.pairplot(
        pairplot_data
    )

    pairplot_path = os.path.join(
        OUTPUT_FOLDER,
        "Pairplot.png"
    )

    pair_plot.savefig(
        pairplot_path,
        dpi=300
    )

    plt.close("all")

    print(
        "Pairplot saved to:"
    )

    print(pairplot_path)

else:

    print(
        "Pairplot skipped because "
        "there are fewer than 2 numerical columns."
    )


# ============================================================
# 18. Missing Values Heatmap
# ============================================================

print("\n" + "-" * 70)
print("17. GENERATING MISSING VALUES HEATMAP")
print("-" * 70)

plt.figure(
    figsize=(12, 6)
)

sns.heatmap(
    df.isnull(),
    cbar=False,
    cmap="viridis",
    yticklabels=False
)

plt.title(
    "Missing Values Heatmap - Crop Yield Dataset"
)

plt.xlabel("Columns")
plt.ylabel("Rows")

plt.tight_layout()

missing_heatmap_path = os.path.join(
    OUTPUT_FOLDER,
    "Missing_Values_Heatmap.png"
)

plt.savefig(
    missing_heatmap_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "Missing values heatmap saved to:"
)

print(missing_heatmap_path)


# ============================================================
# 19. Select Possible Target Column
# ============================================================

print("\n" + "-" * 70)
print("18. TARGET COLUMN DETECTION")
print("-" * 70)

possible_targets = [
    "Yield",
    "yield",
    "Crop_Yield",
    "Crop Yield",
    "crop_yield",
    "Yield_ton_per_hectare",
    "Yield_tons_per_hectare",
    "Production",
    "production"
]

target = None

for col in possible_targets:

    if col in df.columns:

        target = col
        break


if target is not None:

    print(
        "Target Column Detected:",
        target
    )

else:

    print(
        "Target column was not automatically detected."
    )

    print(
        "Target-specific plots will be skipped."
    )


# ============================================================
# 20. Target Distribution
# ============================================================

if target is not None:

    if pd.api.types.is_numeric_dtype(
        df[target]
    ):

        plt.figure(
            figsize=(8, 5)
        )

        sns.histplot(
            data=df,
            x=target,
            bins=20,
            kde=True
        )

        plt.title(
            f"Target Distribution - {target}"
        )

        plt.xlabel(target)
        plt.ylabel("Frequency")

        plt.tight_layout()

        target_distribution_path = os.path.join(
            OUTPUT_FOLDER,
            "Target_Distribution.png"
        )

        plt.savefig(
            target_distribution_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(
            "\nTarget distribution saved to:"
        )

        print(
            target_distribution_path
        )


# ============================================================
# 21. Scatter Plot - First Two Numerical Features
# ============================================================

print("\n" + "-" * 70)
print("19. GENERATING SCATTER PLOT")
print("-" * 70)

if len(numeric_cols) >= 2:

    x_col = numeric_cols[0]
    y_col = numeric_cols[1]

    plt.figure(
        figsize=(8, 6)
    )

    sns.scatterplot(
        data=df,
        x=x_col,
        y=y_col
    )

    plt.title(
        f"Scatter Plot: {x_col} vs {y_col}"
    )

    plt.xlabel(x_col)
    plt.ylabel(y_col)

    plt.tight_layout()

    scatter_path = os.path.join(
        SCATTERPLOT_FOLDER,
        f"Scatterplot_{x_col}_vs_{y_col}.png"
    )

    plt.savefig(
        scatter_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        "Scatterplot saved to:"
    )

    print(scatter_path)

else:

    print(
        "Scatterplot skipped because "
        "there are fewer than 2 numerical columns."
    )


# ============================================================
# 22. Feature vs Target Plots
# ============================================================

if target is not None:

    print("\n" + "-" * 70)
    print("20. FEATURE VS TARGET ANALYSIS")
    print("-" * 70)

    if pd.api.types.is_numeric_dtype(
        df[target]
    ):

        for col in numeric_cols:

            if col == target:

                continue

            plt.figure(
                figsize=(8, 5)
            )

            sns.scatterplot(
                data=df,
                x=col,
                y=target
            )

            plt.title(
                f"{col} vs {target}"
            )

            plt.xlabel(col)
            plt.ylabel(target)

            plt.tight_layout()

            filepath = os.path.join(
                SCATTERPLOT_FOLDER,
                f"{col}_vs_{target}.png"
            )

            plt.savefig(
                filepath,
                dpi=300,
                bbox_inches="tight"
            )

            plt.close()

            print(
                "Saved:",
                filepath
            )


# ============================================================
# 23. Categorical Feature vs Target
# ============================================================

if target is not None:

    if pd.api.types.is_numeric_dtype(
        df[target]
    ):

        for col in categorical_cols:

            if df[col].nunique() <= 20:

                plt.figure(
                    figsize=(10, 6)
                )

                sns.boxplot(
                    data=df,
                    x=col,
                    y=target
                )

                plt.title(
                    f"{col} vs {target}"
                )

                plt.xlabel(col)
                plt.ylabel(target)

                plt.xticks(
                    rotation=45,
                    ha="right"
                )

                plt.tight_layout()

                filepath = os.path.join(
                    BOXPLOT_FOLDER,
                    f"{col}_vs_{target}.png"
                )

                plt.savefig(
                    filepath,
                    dpi=300,
                    bbox_inches="tight"
                )

                plt.close()

                print(
                    "Saved:",
                    filepath
                )


# ============================================================
# 24. Final EDA Summary
# ============================================================

print("\n" + "=" * 70)
print("EDA ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)

print(
    "\nDataset Shape:",
    df.shape
)

print(
    "Numerical Columns:",
    len(numeric_cols)
)

print(
    "Categorical Columns:",
    len(categorical_cols)
)

print(
    "Missing Values:",
    total_missing
)

print(
    "Duplicate Rows:",
    duplicate_count
)

if target is not None:

    print(
        "Target Column:",
        target
    )

else:

    print(
        "Target Column: Not automatically detected"
    )


print("\nAll EDA outputs are saved in:")

print(OUTPUT_FOLDER)

print("=" * 70)