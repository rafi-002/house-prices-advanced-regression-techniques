# Copilot Instructions: House Prices Advanced Regression

## Project Overview
This is a **Kaggle competition workspace** for the "House Prices: Advanced Regression Techniques" challenge. The goal is to predict residential home sale prices in Ames, Iowa based on 79 explanatory variables describing various aspects of residential homes.

## Dataset Structure
- **train.csv** (1460 records): Training data with `SalePrice` (target variable)
- **test.csv** (1459 records): Test data without `SalePrice` for predictions
- **data_description.txt**: Complete feature dictionary defining all 79 variables
- **sample_submission.csv**: Required submission format (Id, SalePrice)

## Key Data Characteristics
- **Target**: `SalePrice` (continuous variable in dollars)
- **Features**: 79 variables including:
  - Numeric: LotArea, YearBuilt, GrLivArea, GarageArea, etc.
  - Ordinal: OverallQual (1-10), OverallCond (1-10), quality ratings (Ex/Gd/TA/Fa/Po)
  - Categorical: MSZoning, Neighborhood, BldgType, Foundation, etc.
- **Missing data**: Many features contain NA values (check data_description.txt - some NAs are meaningful, e.g., "NA" for no garage)

## Critical Conventions
1. **Feature encoding**: Ordinal variables (quality ratings) should be encoded numerically (Ex=5, Gd=4, TA=3, Fa=2, Po=1, NA=0)
2. **Missing values**: Distinguish between missing-as-NA (e.g., no garage) vs. missing data that needs imputation
3. **Submission format**: Must match sample_submission.csv exactly (Id column from test.csv, predicted SalePrice)

## Common Workflow
```python
import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score

# Load data
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# Target and features
y = train['SalePrice']
X = train.drop(['Id', 'SalePrice'], axis=1)
X_test = test.drop(['Id'], axis=1)

# Feature engineering, model training...

# Create submission
submission = pd.DataFrame({
    'Id': test['Id'],
    'SalePrice': predictions
})
submission.to_csv('submission.csv', index=False)
```

## Evaluation Metric
Competition uses **RMSE (Root Mean Squared Error)** between the logarithm of predicted and actual sale prices:
$$\text{RMSLE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(\log(p_i + 1) - \log(a_i + 1))^2}$$

When training models, use `np.log1p(y)` for target transformation and `np.expm1(predictions)` to convert back.

## Common Approaches
- Handle skewness in numeric features using log transformations
- Engineer features: TotalSF (total square footage), Age (YrSold - YearBuilt), HasGarage, etc.
- Consider ensemble methods: XGBoost, LightGBM, stacking
- Use cross-validation with proper logging (5-10 folds typical)

## Reference Files
- [data_description.txt](data_description.txt): Always consult for feature definitions and value mappings
- Past student example available but focus on original analysis
