# Mobile Wallet Fraud and Suspicious Transaction Detection

## 1. Project Overview
DS-505 Data Mining Semester Project.

This project detects suspicious and fraudulent mobile wallet transactions using machine learning and business rules.

## 2. Objectives
- Identify fraudulent transactions.
- Compare different machine learning models.
- Apply business rules for suspicious transaction detection.
- Generate Approve, Review and Block decisions.
- Analyze model performance and fairness.

## 3. Datasets

### Synthetic Dataset
- File: `data/synthetic_mobile_wallet_dataset.csv`
- Rows: 20,000
- Columns: 13
- Generated synthetic mobile wallet transactions.

### PaySim Benchmark Dataset
- Public benchmark: PaySim
- Original dataset: approximately 6.36 million transactions.
- Experimental sample: 500,000 transactions.
- Target: `isFraud`
- Used for benchmark model training and evaluation.

Dataset source: https://www.kaggle.com/datasets/ealaxi/paysim1

## 4. Machine Learning Models
1. Dummy Classifier
2. Logistic Regression
3. Random Forest
4. Isolation Forest

## 5. Evaluation Metrics
- Precision
- Recall
- F1-score
- PR-AUC
- Confusion Matrix

## 6. Business Rules
Six business-rule indicators are used:
- Transfer transactions
- Cash-out transactions
- Large transaction amounts
- Amount greater than sender balance
- Balance mismatch
- Existing fraud flag

## 7. Decision System
The system generates three decisions:
- Approve
- Review
- Block

## 8. Explainability and Fairness
- Feature importance analysis
- Five explained fraud transactions
- Group-wise error-rate analysis
- False positive and false negative analysis

## 9. Testing
Run the tests using:

`pytest -q`

## 10. Installation

`pip install -r requirements.txt`

## 11. Project Limitations
- Fraud transactions are highly imbalanced.
- Some fraudulent transactions may remain undetected.
- Results depend on the selected dataset and model threshold.
- PaySim is a simulated benchmark and may not represent every real-world mobile wallet transaction.

## 12. Project Team
DS-505 Data Mining Semester Project.
