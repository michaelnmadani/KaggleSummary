# Ensembling Strategies & Post-Processing

Detailed patterns from 2024-2026 Kaggle winning solutions.

## Multi-Level Stacking (Gold-Medal Pattern)

Winning solutions use 20-75+ diverse models across 2-3 stacking levels.

### Level 1: Diverse Base Models

Train with identical CV folds. Collect out-of-fold (OOF) predictions from each.

**Model diversity sources:**
- Different algorithms: XGBoost, LightGBM, CatBoost, neural nets, TabPFN
- GPU-accelerated classical ML via RAPIDS cuML: KNN, SVR, Ridge, ElasticNet, Random Forest
- Different feature subsets per model
- Different preprocessing (scaling vs. raw, different encodings)
- Different hyperparameters (shallow vs. deep trees, different regularization)
- Seed averaging: same model with 5+ seeds, average predictions

```python
# cuML example — drop-in sklearn replacement, 50-245x faster on GPU
from cuml.neighbors import KNeighborsRegressor
from cuml.svm import SVR
from cuml.linear_model import Ridge, ElasticNet
from cuml.ensemble import RandomForestRegressor

# Train each as Level 1 model, collect OOF predictions
cuml_knn = KNeighborsRegressor(n_neighbors=20)
cuml_knn.fit(X_train_fold, y_train_fold)
oof_knn[val_idx] = cuml_knn.predict(X_val_fold)
```

### Level 2: Meta-Learner on OOF Predictions

```python
import numpy as np
from sklearn.linear_model import Ridge

# Stack all Level 1 OOF predictions as features
meta_features_train = np.column_stack([
    oof_xgb, oof_lgb, oof_cb, oof_nn, oof_tabpfn,
    oof_knn, oof_svr, oof_ridge, oof_rf,  # cuML models
])
meta_features_test = np.column_stack([
    test_xgb, test_lgb, test_cb, test_nn, test_tabpfn,
    test_knn, test_svr, test_ridge, test_rf,
])

# Meta-learner should be simple to avoid overfitting
meta_model = Ridge(alpha=1.0)
meta_model.fit(meta_features_train, target)
level2_pred = meta_model.predict(meta_features_test)
```

### Level 3 (Optional): Final Combiner

```python
# Combine Level 2 predictions from different meta-learners
# (e.g., Ridge meta + LightGBM meta + weighted average)
final_pred = 0.5 * ridge_meta_pred + 0.3 * lgb_meta_pred + 0.2 * weighted_avg_pred
```

## Weighted Blending

Optimize weights on OOF predictions — simpler than stacking, often sufficient.

```python
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error

oof_predictions = [oof_xgb, oof_lgb, oof_cb, oof_nn]  # list of OOF arrays

def weighted_rmse(weights):
    weights = np.abs(weights) / np.abs(weights).sum()  # normalize
    blended = sum(w * p for w, p in zip(weights, oof_predictions))
    return mean_squared_error(target, blended, squared=False)

result = minimize(weighted_rmse, x0=np.ones(len(oof_predictions)) / len(oof_predictions),
                  method="Nelder-Mead")
weights = np.abs(result.x) / np.abs(result.x).sum()

# Apply to test predictions
test_predictions = [test_xgb, test_lgb, test_cb, test_nn]
final_pred = sum(w * p for w, p in zip(weights, test_predictions))
```

## Rank-Based Blending

Convert predictions to ranks before averaging — handles models with different output scales.
Especially effective for AUC and rank-based metrics.

```python
from scipy.stats import rankdata

def rank_average(predictions_list):
    """Average predictions after converting each to ranks."""
    ranked = [rankdata(p) / len(p) for p in predictions_list]
    return np.mean(ranked, axis=0)

final_pred = rank_average([test_xgb, test_lgb, test_cb, test_nn])
```

## Diversity Measurement

Only add models to ensemble if they provide genuine diversity.

```python
def check_diversity(oof_predictions, names):
    """Print correlation matrix — low correlation = high diversity = good."""
    import pandas as pd
    corr = pd.DataFrame(
        {name: pred for name, pred in zip(names, oof_predictions)}
    ).corr()
    print(corr)
    # Ideal: correlations below 0.95 between any pair
```

## Hill-Climbing Ensemble Selection

Greedy forward selection to find optimal subset and weights.

```python
def greedy_ensemble(oof_list, target, metric_fn, maximize=False):
    """Greedily select models that improve ensemble score."""
    selected = []
    remaining = list(range(len(oof_list)))
    best_score = float("inf") if not maximize else float("-inf")

    while remaining:
        scores = []
        for idx in remaining:
            trial = selected + [idx]
            blended = np.mean([oof_list[i] for i in trial], axis=0)
            score = metric_fn(target, blended)
            scores.append((score, idx))

        scores.sort(reverse=maximize)
        new_score, new_idx = scores[0]

        improves = new_score < best_score if not maximize else new_score > best_score
        if not improves:
            break

        best_score = new_score
        selected.append(new_idx)
        remaining.remove(new_idx)

    return selected, best_score
```

---

## Post-Processing Techniques

Apply after ensembling, before submission.

### Probability Calibration

For log-loss, Brier score, or any metric sensitive to probability quality:

```python
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression

# Option 1: Isotonic regression (preferred when >1000 calibration samples)
iso_reg = IsotonicRegression(out_of_bounds="clip")
iso_reg.fit(oof_pred, target)
calibrated_pred = iso_reg.predict(test_pred)

# Option 2: Platt scaling (logistic calibration, better for small datasets)
from sklearn.linear_model import LogisticRegression
platt = LogisticRegression()
platt.fit(oof_pred.reshape(-1, 1), target)
calibrated_pred = platt.predict_proba(test_pred.reshape(-1, 1))[:, 1]
```

### Power Transform of Predictions

Tune a power parameter on OOF to adjust prediction distribution:

```python
from scipy.optimize import minimize_scalar

def power_adjusted_score(alpha):
    adjusted = np.sign(oof_pred) * np.abs(oof_pred) ** alpha
    return metric_fn(target, adjusted)  # your competition metric

result = minimize_scalar(power_adjusted_score, bounds=(0.5, 2.0), method="bounded")
final_pred = np.sign(test_pred) * np.abs(test_pred) ** result.x
```

### Threshold Optimization (Classification)

For F1, macro-F1, or any threshold-dependent metric:

```python
from sklearn.metrics import f1_score

best_threshold, best_f1 = 0.5, 0
for threshold in np.arange(0.1, 0.9, 0.01):
    preds_binary = (oof_pred > threshold).astype(int)
    f1 = f1_score(target, preds_binary)
    if f1 > best_f1:
        best_f1 = f1
        best_threshold = threshold

final_binary = (test_pred > best_threshold).astype(int)
```

### Target Distribution Matching

When train/test distributions differ (common in playground competitions):

```python
def match_distribution(predictions, target_mean, target_std):
    """Shift predictions to match expected target distribution."""
    pred_mean, pred_std = predictions.mean(), predictions.std()
    return (predictions - pred_mean) / pred_std * target_std + target_mean
```

### Clipping and Rounding

```python
# For bounded targets (e.g., ratings 1-5)
final_pred = np.clip(final_pred, 1.0, 5.0)

# For ordinal targets, optionally round
final_pred = np.round(final_pred).astype(int)
```

---

## Feature Selection (After Mass Feature Engineering)

### Null Importance

Train model, shuffle one feature at a time, measure performance drop.

```python
def null_importance_selection(model, X, y, metric_fn, n_rounds=5, threshold=0.0):
    """Remove features whose shuffled performance >= original performance."""
    base_score = metric_fn(y, model.predict(X))
    importances = {}

    for col in X.columns:
        drops = []
        for _ in range(n_rounds):
            X_shuffled = X.copy()
            X_shuffled[col] = np.random.permutation(X_shuffled[col].values)
            shuffled_score = metric_fn(y, model.predict(X_shuffled))
            drops.append(base_score - shuffled_score)
        importances[col] = np.mean(drops)

    return [col for col, imp in importances.items() if imp > threshold]
```

### Correlation-Based Pruning

```python
def prune_correlated(df, threshold=0.95, importance_dict=None):
    """Among highly correlated features, keep the most important one."""
    corr = df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = set()
    for col in upper.columns:
        correlated = upper.index[upper[col] > threshold].tolist()
        if correlated and importance_dict:
            # Keep the most important, drop the rest
            all_feats = [col] + correlated
            least_important = min(all_feats, key=lambda x: importance_dict.get(x, 0))
            to_drop.add(least_important)
    return list(to_drop)
```

### Adversarial Validation

Detect train/test distribution shift and identify problematic features:

```python
import lightgbm as lgb
import pandas as pd

def adversarial_validation(train_df, test_df, features):
    """Train classifier to distinguish train from test. AUC >> 0.5 = shift exists."""
    combined = pd.concat([
        train_df[features].assign(is_test=0),
        test_df[features].assign(is_test=1),
    ])
    X = combined[features]
    y = combined["is_test"]

    model = lgb.LGBMClassifier(n_estimators=100, verbose=-1)
    from sklearn.model_selection import cross_val_score
    auc = cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean()

    print(f"Adversarial AUC: {auc:.4f}")
    if auc > 0.7:
        print("Significant distribution shift detected!")
        # Feature importance reveals which features cause the shift
        model.fit(X, y)
        imp = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
        print("Top shift-causing features:", imp.head(10).to_dict())

    return auc
```
