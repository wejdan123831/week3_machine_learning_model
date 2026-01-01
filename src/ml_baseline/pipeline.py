from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    return ColumnTransformer(
        transformers=[
            
            ("num", SimpleImputer(strategy="median"), num_cols),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore", drop="first")), # drop="first" يماثل pd.get_dummies(drop_first=True)
                    ]
                ),
                cat_cols,
            ),
        ],
        remainder="drop", 
    )


def build_pipeline(*, X: pd.DataFrame, task: str) -> Pipeline:
    pre = build_preprocessor(X)

    if task == "classification":
       
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        return Pipeline(steps=[("pre", pre), ("model", model)])

   
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(random_state=42)
    return Pipeline(steps=[("pre", pre), ("model", model)])