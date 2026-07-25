# import pandas as pd
# from pathlib import Path
# import random

# # -----------------------------
# # File Paths
# # -----------------------------
# TABULAR_FILE = "tabular_clean.csv"
# OUTPUT_FILE = "paired_dataset.csv"
# IMAGE_ROOT = Path("chest_xray")

# # -----------------------------
# # Random Seed
# # -----------------------------
# random.seed(42)

# # -----------------------------
# # Noise Rate
# # -----------------------------
# # Fraction of records intentionally paired with the "wrong" image label.
# # Without this, Low always -> NORMAL and Critical always -> PNEUMONIA,
# # which means the model could reach perfect accuracy using only ONE
# # modality and ignoring the other. Adding noise forces genuine fusion
# # learning and better reflects real-world messiness.
# NOISE_RATE = 0.15


# def load_images():
#     """
#     Load all chest X-ray image paths along with their labels.
#     """

#     images = []

#     for split in ["train", "test", "val"]:

#         for label in ["NORMAL", "PNEUMONIA"]:

#             folder = IMAGE_ROOT / split / label

#             if not folder.exists():
#                 continue

#             for img in folder.iterdir():

#                 if img.suffix.lower() in [".jpg", ".jpeg", ".png"]:

#                     images.append({
#                         "image_path": str(img),
#                         "image_label": label
#                     })

#     return pd.DataFrame(images)


# def pair_dataset(tabular_df, image_df):
#     """
#     Pair heart records with chest X-ray images.

#     Low Risk      ---> NORMAL image      (85% of the time)
#     Critical Risk ---> PNEUMONIA image   (85% of the time)

#     The remaining 15% are deliberately flipped, so the tabular risk
#     label and the image label are correlated but not perfectly
#     redundant with each other.
#     """

#     normal_images = image_df[
#         image_df["image_label"] == "NORMAL"
#     ]

#     pneumonia_images = image_df[
#         image_df["image_label"] == "PNEUMONIA"
#     ]

#     paired_rows = []

#     for _, row in tabular_df.iterrows():

#         flip = random.random() < NOISE_RATE

#         if row["risk_label"] == "Low":
#             pool = pneumonia_images if flip else normal_images
#         else:
#             pool = normal_images if flip else pneumonia_images

#         image = pool.sample(
#             n=1,
#             replace=True
#         ).iloc[0]

#         new_row = row.to_dict()

#         new_row["image_path"] = image["image_path"]
#         new_row["image_label"] = image["image_label"]

#         paired_rows.append(new_row)

#     return pd.DataFrame(paired_rows)


# def main():

#     tabular_df = pd.read_csv(TABULAR_FILE)

#     image_df = load_images()

#     print(f"\nHeart Records : {len(tabular_df)}")
#     print(f"Chest X-ray Images : {len(image_df)}")

#     print("\nImage Distribution")
#     print(image_df["image_label"].value_counts())

#     paired_df = pair_dataset(
#         tabular_df,
#         image_df
#     )

#     paired_df.to_csv(
#         OUTPUT_FILE,
#         index=False
#     )

#     print("\nPaired Dataset Created Successfully!")

#     # Sanity check: confirm noise was actually applied
#     mismatch_count = (
#         ((paired_df["risk_label"] == "Low") & (paired_df["image_label"] == "PNEUMONIA")) |
#         ((paired_df["risk_label"] == "Critical") & (paired_df["image_label"] == "NORMAL"))
#     ).sum()
#     print(f"\nIntentionally mismatched pairs: {mismatch_count} / {len(paired_df)} "
#           f"({mismatch_count / len(paired_df):.1%})")

#     print("\nFirst Five Records")

#     print(
#         paired_df[
#             [
#                 "risk_label",
#                 "image_label",
#                 "image_path"
#             ]
#         ].head()
#     )


# if __name__ == "__main__":
#     main()