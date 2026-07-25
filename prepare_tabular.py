# import pandas as pd
# import numpy as np

# INPUT_FILE = "heart_cleveland_upload.csv"
# OUTPUT_FILE = "tabular_clean.csv"


# def main():

#     # Load dataset
#     df = pd.read_csv(INPUT_FILE)

#     print("\nOriginal Dataset")
#     print(df.head())

#     # Replace ? with NaN (if any)
#     df.replace("?", np.nan, inplace=True)

#     # Fill missing values
#     for col in df.columns:

#         if df[col].dtype == "object":
#             df[col] = df[col].fillna(df[col].mode()[0])

#         else:
#             df[col] = df[col].fillna(df[col].median())

#     # Create Risk Label
#     # condition = 0 (No Heart Disease)
#     # condition = 1 (Heart Disease)

#     df["risk_label"] = df["condition"].map({
#         0: "Low",
#         1: "Critical"
#     })

#     # Save cleaned data
#     df.to_csv(OUTPUT_FILE, index=False)

#     print("\nCleaned dataset saved as:", OUTPUT_FILE)

#     print("\nRisk Distribution")
#     print(df["risk_label"].value_counts())


# if __name__ == "__main__":
#     main()