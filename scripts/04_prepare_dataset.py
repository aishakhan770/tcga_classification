"""
Our gene data currently has  genes as rows and patients as columns.
We need to flip it so patients are rows and genes are columns,
then attach each patient's known cancer type to their row.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Find the "data" folder
folder_with_our_data = Path(__file__).resolve().parent.parent / "data"

# Load the big table of gene activity numbers
print("Loading gene expression numbers")
gene_data_genes_as_rows = pd.read_csv(folder_with_our_data / "expression_filtered.csv")
print("Current shape (genes, patients):", gene_data_genes_as_rows.shape)

#Flip the table so each patient becomes one row
print("Flipping the table so patients become rows")
gene_data_genes_as_rows = gene_data_genes_as_rows.set_index("sample")   # use gene names as row labels for now
gene_data_patients_as_rows = gene_data_genes_as_rows.T                  # flip rows and columns
gene_data_patients_as_rows.index.name = "sample"                        # now each row label is a patient ID
print("New shape (patients, genes):", gene_data_patients_as_rows.shape)

#Load the file that says which cancer type each patient has
print("the cancer type of each patient")
patient_cancer_type_labels = pd.read_csv(folder_with_our_data / "filtered_labels.csv")
patient_cancer_type_labels = patient_cancer_type_labels.set_index("sample")

# Attach each patient's correct cancer type onto their row of gene data
print("Matching each patient to their cancer type")
full_patient_table = gene_data_patients_as_rows.join(patient_cancer_type_labels, how="inner") #inner will only keep patients that are in both tables.
print("Combined shape (patients, genes + label):", full_patient_table.shape)
print("\nHow many patients per cancer type:")
print(full_patient_table["cancer_type"].value_counts())

# Separate the gene numbers from the cancer type
gene_numbers_only = full_patient_table.drop(columns=["cancer_type"])   # this is what the model will read
correct_cancer_type_answers = full_patient_table["cancer_type"]         # this is what the model will predict

# Save everything to disk
np.save(folder_with_our_data / "X_full.npy", gene_numbers_only.values)
np.save(folder_with_our_data / "y_full.npy", correct_cancer_type_answers.values)
np.save(folder_with_our_data / "gene_names.npy", gene_numbers_only.columns.values)
np.save(folder_with_our_data / "patient_ids.npy", gene_numbers_only.index.values)

print("\n Saved the final training files.")
print("Gene numbers shape:", gene_numbers_only.shape)
print("Answer labels shape:", correct_cancer_type_answers.shape)

# We started with gene activity data where genes were rows and patients
# were columns, then flipped it so each patient became a single row and
# each gene became a column, since that's the shape a machine learning
# model expects. We then loaded the file that tells us each patient's
# real cancer type and joined it onto our flipped gene data by matching
# patient IDs, keeping only patients that appeared in both files. Finally,
# we split the result into X (the gene numbers the model will read) and
# y (the cancer type the model will try to predict), and saved both as
# .npy files so future scripts can load this finished dataset instantly
# without repeating the slow flipping and joining steps again.