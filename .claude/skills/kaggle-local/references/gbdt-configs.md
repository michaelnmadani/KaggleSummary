# GBDT Starter Configurations

Battle-tested configurations from Kaggle winning solutions (2024-2026).

## XGBoost

### Regression
```python
xgb_params = {
    "objective": "reg:squarederror",
    "learning_rate": 0.05,
    "max_depth": 6,
    "n_estimators": 3000,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "min_child_weight": 3,
    "tree_method": "hist",
    "device": "cuda",
    "random_state": 42,
}
```

### Binary Classification
```python
xgb_params = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "learning_rate": 0.05,
    "max_depth": 6,
    "n_estimators": 3000,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "min_child_weight": 3,
    "scale_pos_weight": neg_count / pos_count,  # for imbalanced data
    "tree_method": "hist",
    "device": "cuda",
    "random_state": 42,
}
```

### Multi-class Classification
```python
xgb_params = {
    "objective": "multi:softprob",
    "num_class": n_classes,
    "eval_metric": "mlogloss",
    "learning_rate": 0.05,
    "max_depth": 6,
    "n_estimators": 3000,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "device": "cuda",
    "random_state": 42,
}
```

### Optuna Search Space
```python
def xgb_objective(trial):
    return {
        "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
    }
```

## LightGBM

### Regression
```python
lgb_params = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "n_estimators": 3000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "min_child_samples": 20,
    "device": "gpu",
    "verbose": -1,
    "random_state": 42,
}
```

### Binary Classification
```python
lgb_params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "n_estimators": 3000,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "min_child_samples": 20,
    "is_unbalance": True,  # for imbalanced data
    "device": "gpu",
    "verbose": -1,
    "random_state": 42,
}
```

### Optuna Search Space
```python
def lgb_objective(trial):
    return {
        "learning_rate": trial.suggest_float("lr", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 20, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.3, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
    }
```

## CatBoost

### Regression
```python
cb_params = {
    "loss_function": "RMSE",
    "learning_rate": 0.05,
    "depth": 6,
    "iterations": 3000,
    "l2_leaf_reg": 3.0,
    "random_strength": 1.0,
    "bagging_temperature": 1.0,
    "border_count": 254,
    "boosting_type": "Plain",  # "Ordered" for smaller datasets
    "task_type": "GPU",
    "cat_features": cat_cols,
    "random_seed": 42,
    "verbose": 100,
}
```

### Binary Classification
```python
cb_params = {
    "loss_function": "Logloss",
    "eval_metric": "AUC",
    "learning_rate": 0.05,
    "depth": 6,
    "iterations": 3000,
    "l2_leaf_reg": 3.0,
    "random_strength": 1.0,
    "bagging_temperature": 1.0,
    "auto_class_weights": "Balanced",  # for imbalanced data
    "boosting_type": "Plain",
    "task_type": "GPU",
    "cat_features": cat_cols,
    "random_seed": 42,
    "verbose": 100,
}
```

### Optuna Search Space
```python
def cb_objective(trial):
    return {
        "learning_rate": trial.suggest_float("lr", 0.001, 0.1, log=True),
        "depth": trial.suggest_int("depth", 4, 10),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
        "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
        "border_count": trial.suggest_int("border_count", 32, 255),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 1, 50),
    }
```

## Key Differences

| Aspect | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| Tree growth | Level-wise | Leaf-wise (faster) | Symmetric |
| Primary control | `max_depth` | `num_leaves` | `depth` |
| Categoricals | Manual encoding | Manual encoding | Native (`cat_features`) |
| Speed | Medium | Fastest | Slower (better defaults) |
| Tuning effort | Medium | Medium | Low (good out-of-box) |
| GPU support | `device="cuda"` | `device="gpu"` | `task_type="GPU"` |
| Best for | Fine control | Large data, speed | Heavy categoricals |

## Ensemble Pattern

Always train all three and ensemble:
```python
final_pred = 0.4 * xgb_pred + 0.35 * lgb_pred + 0.25 * cb_pred
```

Optimize weights using scipy.optimize.minimize on OOF predictions.
