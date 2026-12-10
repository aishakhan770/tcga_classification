"""

Random Forest won our comparison (though all three tied). This script
trains it one more time and looks closely at WHERE any mistakes
happened -- which cancer types, if any, got confused with each other.
We also save the trained model to disk so we can reuse it later
without retraining from scratch.
"""

import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path

# Shortcut so we don't retype the folder path every time.
data_folder = Path(__file__).resolve().parent.parent / "data"

# Load the full gene data and cancer type answers.
X = np.load(data_folder / "X_full.npy", allow_pickle=True)
y = np.load(data_folder / "y_full.npy", allow_pickle=True)

# Convert cancer type text labels (like "BRCA") into numbers, since some
# tools prefer numbers -- we keep the original names too, for readable results later.
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
cancer_type_names = label_encoder.classes_   # e.g. ["BRCA", "COAD", "KIRC", "LUAD", "THCA"]

# Same study/quiz split as before, so results are comparable.
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    stratify=y_encoded,
    random_state=42
)

# Fill missing values, learning only from the study group.
imputer = SimpleImputer(strategy="mean")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# Pick the best 2000 genes, learning only from the study group.
selector = SelectKBest(score_func=f_classif, k=2000)
X_train = selector.fit_transform(X_train, y_train)
X_test = selector.transform(X_test)

# Train the winning model: Random Forest.
model = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

# Quiz it and get its guesses.
predictions = model.predict(X_test)

# A classification report shows precision/recall for EACH cancer type
# separately, not just one overall number -- so we can see if any single
# cancer type is harder for the model than the others.
print("Detailed performance per cancer type:")
print(classification_report(y_test, predictions, target_names=cancer_type_names))

# A confusion matrix shows exactly which cancer types got mixed up with
# which. Rows = the TRUE cancer type, columns = what the model GUESSED.
# Numbers on the diagonal = correct guesses. Anything off the diagonal
# = a mistake, and tells us exactly which two cancer types got confused.
print("\nConfusion matrix (rows = actual, columns = predicted):")
print("Order:", list(cancer_type_names))
print(confusion_matrix(y_test, predictions))

# Save the trained model, the imputer, the gene selector, and the label
# encoder together- all four are needed later to use this model on
# brand new patient data.
joblib.dump(model, data_folder / "final_model.pkl")
joblib.dump(imputer, data_folder / "final_imputer.pkl")
joblib.dump(selector, data_folder / "final_gene_selector.pkl")
joblib.dump(label_encoder, data_folder / "final_label_encoder.pkl")
print("\nSaved the trained model and its preprocessing steps to disk.")



# We retrained our winning model, Random Forest, using the same honest
# study/quiz split as before, then looked past the single overall
# accuracy number to see exactly how it performed on each individual
# cancer type, and which cancer types (if any) it occasionally confused
# with one another. We then saved the trained model along with every
# preprocessing step it depends on (the missing-value filler, the gene
# selector, and the label encoder), so this exact trained model can be
# reloaded and reused later without repeating all of today's work.
