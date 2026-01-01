1 # Model Card — Week 3 Baseline
2
3 ## 1) What is the prediction?
4 - **Target (y):** `satisfaction (Binary: 1 for satisfied, 0 for neutral/dissatisfied).`
5 - **Unit of analysis:** one row = One airline passenger trip.
6 - **Decision supported:** Identifying areas of service improvement to increase passenger   loyalty and satisfaction.
7
8 ## 2) Data contract (inference)
9 - **ID passthrough columns:** id
10 - **Required feature columns (X):** 23 features including Age, Flight Distance, Inflight  wifi service, Cleanliness, etc.
11 - **Forbidden columns:** satisfaction (target) and is_high_value (leakage). (target + leakage)
12
13 ## 3) Training recipe
14 - **Split strategy:** random holdout (test_size=0.2, seed=42).
15 - **Baseline:** Baseline: Dummy Classifier (most_frequent).
16 - **Model family:**Random Forest Classifier (Pipeline: SimpleImputer(strategy='median') + StandardScaler + RandomForestClassifier). 
17
18 ## 4) Results (holdout)
19 - **Baseline:** ~56.6% (Predicting the majority class).
20 - **Model:**Random Forest): 96.48% Accuracy, 0.994 ROC AUC ($n=20,781$ test samples)
21
22 ## 5) Limitations + failure modes
23 - Outliers: Although Median Imputation was used to mitigate skewness, extreme           outliers  in   Arrival Delay might still affect individual predictions.

     Categorical Encoding: The model assumes fixed categories for Class and Type of Travel; 
     new categories in production will cause errors.

     Imbalanced Features: If certain passenger groups are underrepresented ($n$ is too small), the model may hide their specific dissatisfaction patterns.



27 ## 6) How to run
28 
# Training
uv run ml-baseline train --target satisfaction

# Prediction
uv run ml-baseline predict --run latest --input data/processed/to_predict.csv --output outputs/predictions.csv