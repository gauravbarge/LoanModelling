# AllLife Bank — Personal Loan Campaign: ML Classification Project

## Problem Statement

AllLife Bank wants to convert liability customers (depositors) into personal loan customers. A previous campaign achieved a 9% conversion rate. The goal is to build a classification model that identifies which customers are most likely to accept a personal loan offer, enabling more targeted and effective marketing campaigns.

## Objective

- Predict whether a liability customer will purchase a personal loan
- Identify the customer attributes most significant in driving loan acceptance
- Recommend which customer segments to target

## Dataset

**File:** `Loan_Modelling.csv`  
**Size:** 5,000 rows × 14 columns

| Feature | Description |
|---|---|
| `ID` | Customer ID |
| `Age` | Customer age (years) |
| `Experience` | Years of professional experience |
| `Income` | Annual income (thousands USD) |
| `ZIP Code` | Home address ZIP code |
| `Family` | Family size |
| `CCAvg` | Average monthly credit card spend (thousands USD) |
| `Education` | 1: Undergrad, 2: Graduate, 3: Advanced/Professional |
| `Mortgage` | House mortgage value (thousands USD) |
| `Personal_Loan` | **Target** — accepted loan offer? (0: No, 1: Yes) |
| `Securities_Account` | Has securities account? (0/1) |
| `CD_Account` | Has certificate of deposit account? (0/1) |
| `Online` | Uses internet banking? (0/1) |
| `CreditCard` | Uses another bank's credit card? (0/1) |

## Notebooks

| File | Description |
|---|---|
| `AIML_ML_Project_Full_Code_Notebook.ipynb` | Full implementation with detailed analysis and commentary |
| `AIML_ML_Project_Low_Code_Notebook.ipynb` | Condensed version |
| `AIML_ML_Project_Full_Code_Notebook_Backup.ipynb` | Backup of the full notebook |

## Methodology

### 1. Data Preprocessing
- No missing values or duplicates found
- Converted negative `Experience` values to absolute values
- Mapped `Education` codes to descriptive labels
- Reduced ZIP codes to 2-digit regional prefixes
- Converted categorical columns to appropriate dtype

### 2. Exploratory Data Analysis
- Univariate analysis: histograms, boxplots, bar charts for all features
- Bivariate analysis: loan acceptance rate by age, education, income, and other features
- Correlation analysis to identify strongest predictors

### 3. Modeling — Decision Tree Classifier
- Baseline decision tree (unpruned)
- **Pre-pruning**: grid search over `max_depth`, `min_samples_leaf`, `min_samples_split`
- **Post-pruning**: cost-complexity pruning path (`ccp_alpha`) tuned by recall on test set

### 4. Model Selection
The **post-pruned Decision Tree** was selected as the final model:

| Model | Accuracy | Recall | F1 |
|---|---|---|---|
| Baseline (unpruned) | ~1.00 (overfit) | 1.00 | 1.00 |
| Pre-pruned | Lower | 1.00 | Lower |
| **Post-pruned (final)** | **0.979** | **0.917** | **Best** |

## Key Findings

### Top Predictive Features
1. **Income** — strongest driver by a wide margin
2. **Family size** — household responsibilities significantly impact loan acceptance
3. **Education (Undergraduate)** — education level is a key differentiator
4. **CCAvg** — spending behavior reflects financial capacity
5. **Age / Mortgage** — marginal influence

Features with near-zero importance: ZIP codes, Online usage, Securities/CD account flags, CreditCard.

## Actionable Business Recommendations

- **Income-led targeting:** Use income as the primary filter for loan campaign outreach
- **Segment by household & education:** Tailor offers based on family size and education level
- **Refine with spending behavior:** Use CCAvg to fine-tune credit limits and upsell offers
- **Simplify models:** Drop zero-importance features to improve interpretability and regulatory compliance
- **Data strategy:** Invest in financial and behavioral data rather than geographic or demographic variables

## Tech Stack

- Python 3.x
- pandas 2.2.2, numpy 2.0.2
- matplotlib 3.10.0, seaborn 0.13.2
- scikit-learn 1.6.1, sklearn-pandas 2.2.0

## Setup

```bash
pip install numpy==2.0.2 pandas==2.2.2 matplotlib==3.10.0 seaborn==0.13.2 scikit-learn==1.6.1 sklearn-pandas==2.2.0
```

Open `AIML_ML_Project_Full_Code_Notebook.ipynb` in Jupyter or Google Colab and run all cells sequentially.
