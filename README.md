# TCGA-Based Multiclass Cancer Classification Using Machine Learning

## About the Project
In this project, I explored the use of machine learning to classify different cancer types using gene expression data from The Cancer Genome Atlas (TCGA).
The analysis focused on five cancer types: Breast Invasive Carcinoma (BRCA), Colon Adenocarcinoma (COAD), Kidney Renal Clear Cell Carcinoma (KIRC), Lung Adenocarcinoma (LUAD) and Thyroid Carcinoma (THCA).
The main objective was to identify patterns in gene expression profiles that could help distinguish between these cancer types and compare the performance of different machine learning algorithms.

## Dataset
The gene expression and clinical phenotype data were obtained from the UCSC Xena platform.
The initial dataset contained:
- 3,102 patient samples
- 20,531 gene expression features
- Five cancer types

I used the clinical phenotype information to identify the required cancer types and select primary tumour samples. The corresponding gene expression profiles were then extracted and matched with their cancer labels.

## Methodology

### 1. Data Exploration and Preparation
I first explored the clinical phenotype file and gene expression matrix to understand their structure and identify the samples relevant to the analysis.
I filtered the data to include the five selected cancer types and extracted the corresponding gene expression profiles. The expression matrix was organised so that each row represented a patient and each column represented a gene.

### 2. Data Preprocessing
I handled missing values and prepared the expression data for machine learning. The dataset was divided into training and testing sets using an 80:20 split while maintaining class proportions.

### 3. Feature Selection
Since the dataset contained more than 20,000 genes, I used SelectKBest with the ANOVA F-test to select the 2,000 most informative features.
Feature selection and imputation were fitted using the training data to avoid information leakage into the test set.

### 4. Model Development
I trained and compared three machine learning algorithms:

- Random Forest
- XGBoost
- Logistic Regression

The models were trained using the selected gene expression features to classify samples into the five cancer categories.

### 5. Model Evaluation
I evaluated model performance using accuracy, precision, recall, classification reports and confusion matrices. The best-performing model was further evaluated, and the trained model and preprocessing components were saved for future use.

## Tools and Technologies
- **Programming Language:** Python
- **Data Handling:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Model Saving:** Joblib
- **Development Environment:** PyCharm

## Running the Project

Clone the repository:

```bash
git clone https://github.com/aishakhan770/tcga_classification.git

cd tcga_classification
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Download the gene expression and clinical phenotype datasets from [UCSC Xena](https://xenabrowser.net/) and place them in the appropriate data directory.

The analysis can be performed using the individual Python scripts for each stage or through `final_script.py`, which provides a consolidated version of the workflow.


## What I Learned
Through this project, I gained practical experience working with high-dimensional gene expression data and applying machine learning to a biological classification problem. I learned how to connect clinical phenotype information with gene expression profiles, handle missing data, perform feature selection and compare different classification algorithms.

The project also helped me understand the importance of proper data splitting and avoiding data leakage when evaluating machine learning models.



**Aisha Khan**

[GitHub Profile](https://github.com/aishakhan770)
