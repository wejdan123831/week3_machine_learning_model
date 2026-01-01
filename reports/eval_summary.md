# Evaluation Summary — Week 3

Fill this in after training a model.

## What you trained


Model family: Random Forest Classifier (Ensemble Method).

Preprocessing: * Dropped non-predictive columns (id, Unnamed: 0).

Categorical encoding using pd.get_dummies to ensure numerical inputs only.

Median Imputation for missing values in Arrival Delay to handle data skewness.

Label Encoding for the target variable satisfaction.

Key hyperparameters: * n_estimators=100 (Number of trees).

random_state=42 (For reproducibility).

## Results

Baseline metrics: ~56.4% (The majority class proportion in the test set)

.Holdout metrics: * Accuracy: 96.18%.Precision: 0.95 (Class 0), 0.97 (Class 1).Recall: 0.98 (Class 0), 0.94 (Class 1)

.Confidence intervals (optional): Not calculated, but the large sample size ($n=103,904$) ensures high statistical significance.
## Error analysis

Worst cases: The model misclassified 559 cases as "Neutral/Dissatisfied" when they were actually "Satisfied" (False Negatives). This often happens in cases with high arrival delays but excellent inflight services.

Any obvious leakage? No. Features like id were removed, and the split was done before training to ensure no data leakage.

Next data fixes to try: Investigate the relationship between Inflight wifi service and satisfaction, as it often has the highest feature importance but might contain noisy ratings
## Recommendation
Would you ship this baseline? Why/why not?
Would you ship this baseline? Yes.

Why/why not?
 1. The accuracy (96.18%) is significantly higher than the baseline. 
 
 2. The model is robust against skewness due to the use of Median imputation and Random Forest's nature. 
 
 3. It follows the "Numerical Inputs Only" requirement and maintains all demographic features as requested.