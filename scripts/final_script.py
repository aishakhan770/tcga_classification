"""
 TCGA Cancer Type Classifier
This combines every step of the project into one file:
1. Filter patient labels down to our 5 target cancer types
2. Pull matching patients out of the big gene expression file
3. Reshape the data so each patient is one row
4. Split into a study group and a hidden quiz group
5. Fill in missing gene values (learned from the study group only)
6. Pick the 2000 most useful genes (learned from the study group only)
7. Train a Random Forest model
8. Evaluate it honestly on the quiz group it never saw
9. Save the trained model so it can be reused later
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

# Shortcut so we don't retype the folder path every time.
data_folder = Path(__file__).resolve().parent.parent / "data"

# The 5 cancer types we chose, and their full names as written in the
# phenotype file (the file only has full names, not short codes).
target_cancers = {
    "BRCA": "breast invasive carcinoma",
    "LUAD": "lung adenocarcinoma",
    "KIRC": "kidney clear cell carcinoma",
    "COAD": "colon adenocarcinoma",
    "THCA": "thyroid carcinoma",
}

# Load the phenotype file and filter to our 5 cancer types,
# keeping only Primary Tumor samples (not metastatic or normal tissue).
print(" Filtering patient labels :")
pheno_path = data_folder / "phenotype.tsv" / "TCGA_phenotype_denseDataOnlyDownload.tsv"
pheno = pd.read_csv(pheno_path, sep="\t")

filtered_labels = pheno[
    (pheno["_primary_disease"].isin(target_cancers.values())) &
    (pheno["sample_type"] == "Primary Tumor")
].copy()

disease_to_code = {v: k for k, v in target_cancers.items()}
filtered_labels["cancer_type"] = filtered_labels["_primary_disease"].map(disease_to_code)
filtered_labels = filtered_labels[["sample", "cancer_type"]].set_index("sample")

print("Patients kept after filtering:", len(filtered_labels))

# Pull only the matching patient columns out of the big gene file.
# We check the header first so we never load unwanted patient columns into memory.
print(" Extracting matching patients from the gene expression file :")
expr_path = data_folder / "geneExp.xena.gz"
wanted_samples = set(filtered_labels.index)

header = pd.read_csv(expr_path, sep="\t", compression="gzip", nrows=0)
all_columns = header.columns.tolist()
columns_to_keep = [all_columns[0]] + [c for c in all_columns if c in wanted_samples]

expression_data = pd.read_csv(expr_path, sep="\t", compression="gzip", usecols=columns_to_keep)

# Reshape so each patient is a row, each gene is a column
# (genes come in as rows, patients as columns - we flip that here).
print("Step 3: Reshaping data :")
expression_data = expression_data.set_index("sample").T
expression_data.index.name = "sample"

# Attach each patient's known cancer type. how="inner" keeps only patients
# present in BOTH files, dropping anyone missing gene data or a label.
full_table = expression_data.join(filtered_labels, how="inner")

X = full_table.drop(columns=["cancer_type"]).values
y_text = full_table["cancer_type"].values

print("Final dataset shape (patients, genes):", X.shape)

# Convert cancer type text labels (like "BRCA") into numbers, since some
# tools need numbers - we keep the original names too for readable results.
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y_text)
cancer_type_names = label_encoder.classes_

#  Split into a study group (80%) and hidden quiz group (20%) FIRST.
# This must happen BEFORE feature selection, or the quiz group's info
# leaks into which genes we pick -- a bug we caught and fixed earlier.
print("Step 4: Splitting into study and quiz groups:")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Fill in missing gene values. We learn the average from the
# study group only, then apply that same average to the quiz group.
print(" Filling in missing values :")
imputer = SimpleImputer(strategy="mean")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

#  Pick the 2000 most useful genes, learned from the study group only.
print(" Selecting the most useful genes :")
selector = SelectKBest(score_func=f_classif, k=2000)
X_train = selector.fit_transform(X_train, y_train)
X_test = selector.transform(X_test)

#Train the Random Forest model.
# (We tried XGBoost and Logistic Regression too during development ,
# all three tied at 99.84% accuracy, so we kept Random Forest as final.)
print("Training Random Forest :")
model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

#Evaluate honestly on the quiz group it has never seen.
print(" Evaluating on the quiz group...\n")
predictions = model.predict(X_test)

print("Detailed performance per cancer type:")
print(classification_report(y_test, predictions, target_names=cancer_type_names))

print("Confusion matrix (rows = actual, columns = predicted):")
print("Order:", list(cancer_type_names))
print(confusion_matrix(y_test, predictions))

#Save everything needed to reuse this model later.
joblib.dump(model, data_folder / "final_model.pkl")
joblib.dump(imputer, data_folder / "final_imputer.pkl")
joblib.dump(selector, data_folder / "final_gene_selector.pkl")
joblib.dump(label_encoder, data_folder / "final_label_encoder.pkl")
print("\nSaved the trained model and its preprocessing steps to disk.")


# We took real cancer patient data from TCGA (via UCSC Xena), covering
# 5 different cancer types, and filtered it down to only the patients
# and sample types we needed. We reshaped the gene expression data into
# the format a machine learning model expects, then carefully split our
# patients into a study group and a completely hidden quiz group before
# doing any further processing, to avoid the quiz group leaking
# information into our gene selection step. After filling in a small
# number of missing gene values and narrowing 20,531 genes down to the
# 2,000 most informative ones, we trained a Random Forest model and
# evaluated it honestly on patients it had never seen. The final model
# correctly classified the cancer type for the vast majority of test
# patients, with only a single misclassification out of over 600
# a strong, properly validated result.
