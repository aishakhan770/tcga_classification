"""
Filter the TCGA phenotype file down to our 5 target cancer types,
keeping only Primary Tumor samples for a clean classification task.
Saves the filtered sample list + labels for the next step.
"""
import pandas as pd
import os

# Build paths relative to this script's location, not the working directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)  # scripts/ -> tcga_classifier/
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')

pheno_path = os.path.join(DATA_DIR, 'phenotype.tsv', 'TCGA_phenotype_denseDataOnlyDownload.tsv')
pheno = pd.read_csv(pheno_path, sep='\t')

target_cancers = {
    'BRCA': 'breast invasive carcinoma',
    'LUAD': 'lung adenocarcinoma',
    'KIRC': 'kidney clear cell carcinoma',
    'COAD': 'colon adenocarcinoma',
    'THCA': 'thyroid carcinoma',
}

filtered = pheno[
    (pheno['_primary_disease'].isin(target_cancers.values())) &
    (pheno['sample_type'] == 'Primary Tumor')
].copy()

disease_to_code = {v: k for k, v in target_cancers.items()}
filtered['cancer_type'] = filtered['_primary_disease'].map(disease_to_code)

print("Samples per cancer type:")
print(filtered['cancer_type'].value_counts())
print("\nTotal filtered samples:", len(filtered))

output_path = os.path.join(DATA_DIR, 'filtered_labels.csv')
filtered[['sample', 'cancer_type']].to_csv(output_path, index=False)
print(f"\nSaved to {output_path}")