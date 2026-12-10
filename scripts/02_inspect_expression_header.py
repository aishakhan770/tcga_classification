"""
Peek at the header of the large gene expression matrix to check sample
column naming, without loading the full ~1.6GB matrix into memory.
"""
import pandas as pd
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

expr_path = os.path.join(DATA_DIR, 'geneExp.xena.gz')

# nrows=0 reads only the header row
header = pd.read_csv(expr_path, sep='\t', compression='gzip', nrows=0)
columns = header.columns.tolist()

print("Total columns:", len(columns))
print("First column (gene ID column):", columns[0])
print("First 5 sample columns:", columns[1:6])