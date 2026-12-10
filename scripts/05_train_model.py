"""
We split our 3,102 patients into a study group and a quiz group FIRST,
before picking our best genes. This avoids "data leakage", where the
gene-picking step accidentally gets hints from patients it's not
supposed to see yet. We then train three models and compare which
one performs best.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
from pathlib import Path

# Shortcut so we don't retype the folder path every time.
data_folder = Path(__file__).resolve().parent.parent / "data"

# Load the full gene data (not the pre-selected 2000, we now select
# genes AFTER splitting, not before, to avoid data leakage).
X = np.load(data_folder / "X_full.npy", allow_pickle=True)
y = np.load(data_folder / "y_full.npy", allow_pickle=True)

print("Total patients:", X.shape[0], " Total genes available:", X.shape[1])

# XGBoost needs cancer type labels as numbers instead of text.
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

#Split into study group (80%) and quiz group (20%) FIRST.
# stratify=y_encoded keeps the same mix of cancer types in both groups.
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded,
    test_size=0.2,
    stratify=y_encoded,
    random_state=42
)

print("Study group size:", X_train.shape[0])
print("Quiz group size:", X_test.shape[0])

#Fill in missing values. We "learn" the average from the
# study group only, then apply that same average to fill gaps in the
# quiz group too - this keeps the quiz group honestly untouched.
imputer = SimpleImputer(strategy="mean")
X_train = imputer.fit_transform(X_train)   # learn + apply on study group
X_test = imputer.transform(X_test)          # only apply (no learning) on quiz group

#Pick the best 2000 genes using ONLY the study group.
# The quiz group has zero influence on which genes get picked.
selector = SelectKBest(score_func=f_classif, k=2000)
X_train = selector.fit_transform(X_train, y_train)   # learn + apply on study group
X_test = selector.transform(X_test)                   # only apply on quiz group

print("Genes kept after selection:", X_train.shape[1])

# Define the three models we want to compare.
models_to_try = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200, eval_metric="mlogloss", random_state=42
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
}

#Train each model on the study group, test on the quiz group.
results = {}
for model_name, model in models_to_try.items():
    print(f"\nTraining {model_name}...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    results[model_name] = accuracy
    print(f"{model_name} accuracy: {accuracy:.2%}")

# Compare all three side by side.
print("\n FINAL COMPARISON")
for model_name, accuracy in sorted(results.items(), key=lambda x: -x[1]):
    print(f"{model_name}: {accuracy:.2%}")

best_model_name = max(results, key=results.get)
print(f"\nBest performing model: {best_model_name}")



# We fixed a subtle but important bug from our first attempt: last time,
# we picked our best 2000 genes using ALL patients before splitting into
# study and quiz groups, which let the quiz group's information leak into
# our gene selection process and made our accuracy look artificially
# perfect. This time, we split into study and quiz groups first, then
# picked the best genes using only the study group, so the quiz group
# stayed completely untouched and unseen until the very final test. We
# then trained Random Forest, XGBoost, and Logistic Regression the same
# way as before and compared their honest, leak-free accuracy scores.
