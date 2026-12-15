# Model Card — Malligai Fibernet Churn Prediction

## 1. What the model does

This model predicts whether a Malligai Fibernet customer is likely to churn. It helps the retention team identify customers who may need a follow-up call or a suitable retention offer. The model supports decision-making but does not make decisions automatically.

## 2. Data

The model uses 600 cleaned customer records. The data was divided into 450 training rows and 150 testing rows using stratified sampling. Six numerical features and two categorical features were used. The target variable is `churned`. Customer ID, area, area type and final bill information were excluded from the normal prediction features. Missing numerical values are handled using a median imputer fitted within the training pipeline.

## 3. Results

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage Logistic | 0.993 | 1.000 | 0.975 | 0.987 |

Balanced Logistic Regression is preferred for the retention objective because it identifies 24 of the 40 customers who churned in the test set, compared with 15 identified by ordinary Logistic Regression. Its higher recall is important because a missed churner represents approximately ₹8,388 in annual revenue, while a retention call costs approximately ₹50.

## 4. Fairness check

The rural group had 68 customers, an actual churn rate of 26.5%, and recall of 0.500. The urban group had 82 customers, an actual churn rate of 26.8%, and recall of 0.682. Although actual churn rates are similar, the model identifies a smaller proportion of rural churners. MFN should investigate this difference and monitor model performance across groups.

## 5. Limitations and safe use

The dataset contains only 600 cleaned customer records, so the results may not represent all future customers. Predictions are estimates, not guaranteed outcomes. The model must not automatically deny services, change prices or make customer eligibility decisions. Human review is required before contacting customers or making retention offers. The leakage experiment using `final_bill_raised` achieved 0.993 accuracy, but this feature contains information associated with the churn outcome and must not be used for genuine future predictions.