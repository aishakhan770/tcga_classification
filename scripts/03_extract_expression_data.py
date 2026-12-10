"""
The big gene expression file has data for 11,070 patients (ALL cancer types).
We only want the 3,125 patients from OUR 5 chosen cancer types.
This script pulls out just those matching patients and saves a smaller file.
"""

import pandas as pd
import os

# Find our folders automatically, no matter where this runs from
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))   # folder this script sits in
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)                 # one level up = tcga_classifier
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

labels_path = os.path.join(DATA_DIR, 'filtered_labels.csv')
expr_path = os.path.join(DATA_DIR, 'geneExp.xena.gz')
output_path = os.path.join(DATA_DIR, 'expression_filtered.csv')

#  Load our list of 3,125 patients we care about
labels = pd.read_csv(labels_path)
print(" Loaded", len(labels), "patients we want")

# Turn the patient ID column into a "set" (a fast lookup list)
wanted_samples = set(labels['sample'])

# Peek at the big file's column names only (not the actual data yet)
# nrows=0 means "just show me the header row, skip the millions of data cells"
header = pd.read_csv(expr_path, sep='\t', compression='gzip', nrows=0)
all_columns = header.columns.tolist()
print("done: Big file has", len(all_columns), "total columns")

# which columns to actually keep
# Always keep the first column (gene names), plus only OUR wanted patients
columns_to_keep = [all_columns[0]] + [c for c in all_columns if c in wanted_samples]
print("done: Keeping", len(columns_to_keep) - 1, "matching patients")

# Now read the big file for real, but ONLY those columns
# This is the memory-saving trick, pandas skips every column we didn't ask for
print(" Reading filtered data now :")
expression_filtered = pd.read_csv(
    expr_path,
    sep='\t',
    compression='gzip',
    usecols=columns_to_keep
)
print(" Filtered data shape is", expression_filtered.shape)

#Save the smaller result so we never have to repeat this slow step
expression_filtered.to_csv(output_path, index=False)
print("done: Saved to", output_path)