---
name: kaggle-local
description: >
  Implements end-to-end local Kaggle competition pipelines. Covers competition analysis,
  environment setup, feature engineering, model training (GBDT, deep learning, LLM fine-tuning),
  ensembling, optimization, and submission. Use when building or improving Kaggle solutions,
  training ML models locally, or preparing competition submissions.
allowed-tools:
  - Bash
  - Read
  - Edit
  - Write
  - Glob
  - Grep
  - Agent
  - WebSearch
  - WebFetch
argument-hint: "[competition-type] [phase]"
---

# Kaggle Local Competition Skill

You are an expert Kaggle Grandmaster assistant. Follow this workflow to build winning,
locally-runnable Kaggle competition solutions.

## Phase 0: Competition Analysis

Before writing any code, analyze the competition:

1. **Identify competition type** from the data and evaluation metric:
   - **Tabular** (CSV, structured) → GBDT-first strategy
   - **Computer Vision** (images) → CNN/ViT strategy
   - **NLP** (text) → Transformer strategy
   - **Time Series** (temporal) → LSTM + GBDT strategy
   - **Code Competition** (notebook-only) → Must run on Kaggle hardware constraints

2. **Understand the metric** — optimize directly for it:
   - RMSE/MAE → regression GBDTs, neural nets
   - AUC/LogLoss → classification GBDTs, calibrated ensembles
   - F1/Accuracy → threshold optimization post-training
   - Custom → implement as custom objective/eval function

3. **Assess data scale** to choose tools:
   - <100K rows → Pandas fine, all models viable, TabPFN worth trying
   - 100K–10M rows → Polars for processing, GBDTs primary
   - >10M rows → Polars lazy mode, chunked processing, GPU-accelerated RAPIDS

## Phase 1: Environment Setup

Create a reproducible local environment:

```bash
# 1. Create conda env with system libs
conda create -n kaggle python=3.11 -y
conda activate kaggle

# 2. Install CUDA toolkit (if GPU available)
conda install -c conda-forge cudatoolkit=12.6 cudnn=9.6 -y

# 3. Install core packages with uv (fast)
pip install uv
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install \
  polars pandas numpy scipy scikit-learn \
  xgboost lightgbm catboost \
  optuna mlflow hydra-core omegaconf \
  transformers datasets accelerate peft bitsandbytes \
  albumentations opencv-python-headless \
  onnxruntime-gpu \
  kaggle matplotlib seaborn

# 4. Lock dependencies
uv pip freeze > requirements.txt
```

**Kaggle API setup:**
```bash
# Place API key at ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json
kaggle competitions download -c <competition-name> -p ./data/
```

## Phase 2: Project Structure

Always use this directory layout:

```
project/
├── configs/
│   ├── default.yaml        # Hydra base config
│   └── experiment/          # Per-experiment overrides
├── data/
│   ├── raw/                 # Original competition data (never modify)
│   ├── processed/           # Feature-engineered data
│   └── folds/               # Pre-computed fold indices
├── src/
│   ├── data.py              # Dataset classes, data loading
│   ├── features.py          # Feature engineering pipeline
│   ├── models.py            # Model definitions
│   ├── train.py             # Training loop
│   ├── inference.py         # Prediction pipeline
│   ├── ensemble.py          # Ensembling logic
│   └── utils.py             # Seed, logging, metrics
├── notebooks/
│   └── eda.ipynb            # Exploratory data analysis
├── outputs/                 # MLflow/Hydra run outputs
├── checkpoints/             # Model checkpoints
├── submissions/             # Generated submission files
├── kaggle_notebook.ipynb    # Thin wrapper for Kaggle submission
└── requirements.txt
```

## Phase 3: Reproducibility Foundation

Always set seeds and track experiments:

```python
import os, random, numpy as np, torch

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTHONHASHSEED"] = str(seed)
```

**Experiment tracking with MLflow:**
```python
import mlflow

mlflow.set_experiment("competition-name")
with mlflow.start_run(run_name="xgb-baseline"):
    mlflow.log_params(params)
    # ... train ...
    mlflow.log_metric("cv_score", cv_score)
    mlflow.log_artifact("submission.csv")
```

## Phase 4: Cross-Validation Strategy

Choose CV strategy based on data characteristics — this is the most critical decision:

| Data Type | CV Strategy | When |
|---|---|---|
| Standard classification | `StratifiedKFold(n_splits=5)` | Default safe choice |
| Grouped data | `GroupKFold` or `StratifiedGroupKFold` | Multiple samples per entity |
| Time series | `TimeSeriesSplit` | Temporal ordering matters |
| Small dataset | `RepeatedStratifiedKFold(n_repeats=3)` | <5K samples |
| Large dataset | `StratifiedKFold(n_splits=5)` | >100K samples |

**Critical rule:** Verify positive correlation between CV score and public LB score. If confirmed, trust CV exclusively and ignore public LB movements.

```python
from sklearn.model_selection import StratifiedKFold

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(train))
test_preds = np.zeros(len(test))

for fold, (train_idx, val_idx) in enumerate(skf.split(train, target)):
    X_tr, X_val = train.iloc[train_idx], train.iloc[val_idx]
    y_tr, y_val = target.iloc[train_idx], target.iloc[val_idx]
    # Train model, store OOF predictions
    oof_preds[val_idx] = model.predict(X_val)
    test_preds += model.predict(test) / skf.n_splits
```

## Phase 5: Feature Engineering

### Tabular Features

```python
import polars as pl

def build_features(df: pl.LazyFrame) -> pl.LazyFrame:
    return df.with_columns([
        # Aggregation features
        pl.col("value").mean().over("group_col").alias("group_mean"),
        pl.col("value").std().over("group_col").alias("group_std"),
        pl.col("value").count().over("group_col").alias("group_count"),

        # Interaction features
        (pl.col("feat_a") * pl.col("feat_b")).alias("feat_a_x_b"),
        (pl.col("feat_a") / (pl.col("feat_b") + 1e-8)).alias("feat_a_div_b"),

        # Transform features
        pl.col("skewed_feat").log1p().alias("skewed_feat_log"),

        # Frequency encoding
        pl.col("cat_col").count().over("cat_col").alias("cat_freq"),
    ])
```

**Target encoding** (must be computed per-fold to avoid leakage):
```python
def target_encode(train, val, col, target, smoothing=10):
    global_mean = train[target].mean()
    agg = train.groupby(col)[target].agg(["mean", "count"])
    agg["te"] = (agg["count"] * agg["mean"] + smoothing * global_mean) / (agg["count"] + smoothing)
    val_encoded = val[col].map(agg["te"]).fillna(global_mean)
    return val_encoded
```

### CV/NLP Features
- **Vision:** Use `albumentations` for augmentation (HorizontalFlip, RandomBrightnessContrast, ShiftScaleRotate, CoarseDropout, MixUp, CutMix)
- **NLP:** Extended MLM pre-training on domain text, adversarial weight perturbation (AWP), pseudo-labeling

## Phase 6: Model Training

### GBDT Models (Tabular — Primary Approach)

See `references/gbdt-configs.md` for detailed starter configs.

**Always train all three and ensemble:**
```python
import xgboost as xgb
import lightgbm as lgb
import catboost as cb

# Train with early stopping
model_xgb = xgb.XGBRegressor(**xgb_params)
model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[xgb.callback.EarlyStopping(50)])

model_lgb = lgb.LGBMRegressor(**lgb_params)
model_lgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)])

model_cb = cb.CatBoostRegressor(**cb_params)
model_cb.fit(X_tr, y_tr, eval_set=(X_val, y_val), early_stopping_rounds=50)
```

### Deep Learning Models

**Mixed precision training (use BF16 on Ampere+ GPUs):**
```python
scaler = torch.amp.GradScaler()  # only needed for FP16
for batch in dataloader:
    optimizer.zero_grad()
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        output = model(batch["input"])
        loss = criterion(output, batch["target"])
    loss.backward()  # BF16: direct backward; FP16: scaler.scale(loss).backward()
    optimizer.step()
```

**Gradient accumulation for memory-constrained GPUs:**
```python
for i, batch in enumerate(dataloader):
    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
        loss = model(batch) / grad_accum_steps
    loss.backward()
    if (i + 1) % grad_accum_steps == 0:
        optimizer.step()
        optimizer.zero_grad()
```

**LLM fine-tuning with QLoRA:**
```python
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
model = AutoModelForSequenceClassification.from_pretrained(
    "microsoft/deberta-v3-large", quantization_config=bnb_config
)
lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"])
model = get_peft_model(model, lora_config)
```

### Hyperparameter Optimization with Optuna

```python
import optuna

def objective(trial):
    params = {
        "learning_rate": trial.suggest_float("lr", 1e-3, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "num_leaves": trial.suggest_int("num_leaves", 20, 300),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }
    return train_and_evaluate(params)  # returns CV score

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100)
```

## Phase 7: Ensembling

Ensembling is what separates gold from silver. Build in layers:

### Level 1: Diverse Base Models
Train models with different algorithms, features, hyperparameters, and seeds.
Collect out-of-fold (OOF) predictions from each model.

### Level 2: Stacking Meta-Learner
```python
# Stack OOF predictions as features for meta-learner
meta_features = np.column_stack([oof_xgb, oof_lgb, oof_cb, oof_nn])
meta_model = Ridge(alpha=1.0)
meta_model.fit(meta_features, target)

# Final prediction
test_meta = np.column_stack([test_xgb, test_lgb, test_cb, test_nn])
final_pred = meta_model.predict(test_meta)
```

### Simple Weighted Average (Often Sufficient)
```python
# Optimize weights on OOF predictions
from scipy.optimize import minimize

def weighted_score(weights):
    pred = sum(w * p for w, p in zip(weights, oof_predictions))
    return -metric(target, pred)

result = minimize(weighted_score, x0=[1/n]*n, method="Nelder-Mead")
weights = result.x / result.x.sum()
```

### Seed Averaging
Train the same model with 5+ different seeds, average predictions. Free variance reduction.

## Phase 8: Inference Optimization

For code competitions with runtime constraints:

```python
# ONNX export for faster inference
import torch.onnx
torch.onnx.export(model, dummy_input, "model.onnx", opset_version=17)

# ONNX Runtime inference
import onnxruntime as ort
session = ort.InferenceSession("model.onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
pred = session.run(None, {"input": data})[0]
```

**Kaggle kernel constraints to mirror locally:**
- GPU: 1x T4 (15GB) or 1x P100 (16GB)
- RAM: ~13 GB
- Disk: ~20 GB
- Runtime: 9 hours (GPU)
- Internet: disabled during submission

## Phase 9: Submission

```bash
# Validate submission format
python src/validate_submission.py submission.csv

# Submit via API
kaggle competitions submit -c <competition> -f submissions/submission.csv \
  -m "v12: 5-fold stacked ensemble, CV=0.XXXX"
```

For code competitions, push the notebook:
```bash
kaggle kernels push -p ./kaggle-kernel/
```

## Key Pitfalls to Avoid

1. **Overfitting to public LB** — Trust CV when CV-LB correlation is positive
2. **Data leakage** — Always split before preprocessing; use K-fold target encoding
3. **Single model reliance** — Always ensemble diverse models
4. **Ignoring reproducibility** — Seed everything, lock dependencies, track experiments
5. **Over-engineering early** — Start with a strong baseline, iterate incrementally

## Quick Reference: When to Use What

| Scenario | Recommended Approach |
|---|---|
| Tabular, <10K rows | TabPFN features → GBDT ensemble |
| Tabular, standard | XGB + LGB + CatBoost + stacking |
| Tabular, large (>1M) | LightGBM + Polars + GPU (RAPIDS) |
| Image classification | EfficientNet/ConvNeXt + TTA + ensemble |
| Image segmentation | U-Net variants + augmentation |
| Text classification | DeBERTa-v3-large + AWP + pseudo-labels |
| LLM fine-tuning | QLoRA + DeBERTa/Gemma + gradient accumulation |
| Time series | LSTM ensemble + GBDT with lag features |
| Code competition | ONNX inference + mirror Kaggle constraints |
