---
name: kaggle-local
description: >
  Implements end-to-end local Kaggle competition pipelines including tabular, vision,
  NLP, and time series. Covers competition analysis, environment setup (conda+uv, CUDA),
  feature engineering, model training (XGBoost, LightGBM, CatBoost, AutoGluon, deep learning,
  LLM QLoRA), RAPIDS GPU acceleration, multi-level stacking ensembles, ONNX inference
  optimization, and submission automation. Use when building Kaggle solutions, training ML
  models locally, optimizing leaderboard scores, or preparing competition submissions.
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

Expert Kaggle Grandmaster workflow for building winning, locally-runnable solutions.

**Supporting files** (read on demand for implementation details):
- `references/environment-setup.md` — Full environment, tracking, and data processing setup
- `references/gbdt-configs.md` — XGBoost, LightGBM, CatBoost starter configs + Optuna spaces
- `references/deep-learning-recipes.md` — Vision, NLP, time series architectures and training
- `references/ensembling-strategies.md` — Stacking, blending, weighting, and post-processing
- `templates/hydra-config.yaml` — Base Hydra config template for new competitions

---

## Phase 0: Competition Analysis

Before writing any code, determine strategy from data and metric:

| Competition Type | Signal | Primary Strategy |
|---|---|---|
| Tabular (<100K rows) | CSV, structured | AutoGluon baseline → TabPFN features → GBDT stack |
| Tabular (>100K rows) | CSV, large | XGB + LGB + CatBoost + RAPIDS cuML stacking |
| Computer Vision | Images | EfficientNet/ConvNeXt/EVA-02 via `timm` + TTA |
| NLP / Text | Text data | DeBERTa-v3-large + AWP + pseudo-labeling |
| LLM Fine-tuning | Generative | QLoRA 4-bit + gradient accumulation |
| Time Series | Temporal | TFT/PatchTST + LSTM + GBDT with lag features |
| Code Competition | Notebook-only | All above + ONNX optimization + mirror Kaggle limits |

**Metric → optimization target:** Implement the competition metric as a custom eval function. Optimize directly for it in CV — not a proxy metric.

**Deliverable:** Write a `COMPETITION_PLAN.md` documenting: competition type, metric, data scale, strategy, CV scheme, and target models before proceeding.

---

## Phase 1: Environment & Project Setup

Read `references/environment-setup.md` for the complete setup guide. Key steps:

1. Create conda env with `cuda-toolkit` (not `cudatoolkit`) + uv for fast pip installs
2. Download competition data via Kaggle API
3. Create project structure:

```
project/
├── configs/           # Hydra configs (copy from templates/hydra-config.yaml)
├── data/raw/          # Original data (never modify)
├── data/processed/    # Engineered features
├── data/folds/        # Pre-computed fold indices
├── src/               # All Python modules
├── checkpoints/       # Model weights
├── submissions/       # Generated CSVs
└── notebooks/         # EDA only
```

Adapt structure as needed for multi-modal competitions (e.g., separate `data/images/`, `data/text/`).

**Gate check:** Verify `python -c "import torch; print(torch.cuda.is_available())"` returns True before proceeding.

---

## Phase 2: EDA & Cross-Validation

### Exploratory Data Analysis
- Check target distribution, class balance, missing values, feature types
- Use adversarial validation to detect train/test distribution shift:
  - Train a classifier to distinguish train vs test rows
  - If AUC >> 0.5, significant shift exists — adjust strategy accordingly
- Identify group structure (correlated samples) for proper CV

### CV Strategy Selection

| Data Characteristic | Strategy | Rationale |
|---|---|---|
| Standard classification | `StratifiedKFold(5)` | Safe default, preserves class ratios |
| Grouped samples | `StratifiedGroupKFold` | Prevents leakage between correlated samples |
| Temporal ordering | `TimeSeriesSplit` | Respects time; walk-forward validation |
| Small dataset (<5K) | `RepeatedStratifiedKFold(5, 3)` | Reduces variance of CV estimate |

**Critical rule:** Verify positive correlation between CV score and public LB score early. If confirmed, trust CV exclusively and ignore LB fluctuations. This prevents catastrophic shake-up.

**Gate check:** Run a trivial baseline (mean/mode prediction) through the full CV pipeline to verify infrastructure works before building real models.

---

## Phase 3: Feature Engineering

Use **Polars lazy mode** for datasets >100K rows (3-10x faster than Pandas, 30-60% less memory).

### Tabular Feature Patterns
- **Aggregations:** GroupBy stats (mean, std, min, max, count) over categorical groups
- **Interactions:** Products, ratios, differences of feature pairs
- **Transforms:** log1p for skewed distributions, frequency encoding for categoricals
- **Target encoding:** Must be computed per CV fold to prevent leakage (smoothed with global mean)
- **TabPFN features:** For datasets <10K rows, use TabPFN predictions as meta-features fed into GBDTs

Generate features aggressively (hundreds to thousands), then use model-based selection (permutation importance, SHAP, or null importance) to prune.

See `references/deep-learning-recipes.md` for vision augmentation (albumentations, CutMix, TTA) and NLP feature techniques (AWP, pseudo-labeling, extended MLM pre-training).

**Gate check:** Verify no data leakage — features with suspiciously high importance or CV scores much better than expected are red flags.

---

## Phase 4: Model Training

### Tabular: GBDT-First Approach

Read `references/gbdt-configs.md` for complete starter configs and Optuna search spaces.

1. **AutoGluon baseline** (often competitive with manual tuning):
   ```python
   from autogluon.tabular import TabularPredictor
   predictor = TabularPredictor(label="target", eval_metric="rmse").fit(
       train_data, time_limit=3600, presets="best_quality"
   )
   ```
2. **Train XGBoost + LightGBM + CatBoost** individually with early stopping
3. **RAPIDS cuML** for GPU-accelerated sklearn models (KNN, SVR, Ridge, RF) — 50-60x speedup
4. **Hyperparameter optimization** with Optuna (TPE sampler, 100+ trials, median pruner)
5. Always use `torch.compile(model)` for neural nets (20-50% speedup on PyTorch 2.x)

### Deep Learning

Read `references/deep-learning-recipes.md` for architecture selection, training recipes, and code.

Key decisions:
- **Vision:** Use `timm.create_model()` for pretrained models; progressive resizing
- **NLP:** DeBERTa-v3-large with AWP; LoRA target modules are `query_proj`, `key_proj`, `value_proj` (not `q_proj`)
- **Time series:** Temporal Fusion Transformer or PatchTST, supplemented with BiLSTM
- **Memory-constrained:** BF16 autocast + gradient checkpointing + gradient accumulation + 8-bit optimizer

**Gate check:** Compare each model's OOF score against the baseline. Models that don't improve over the baseline should be investigated or dropped.

---

## Phase 5: Ensembling

Read `references/ensembling-strategies.md` for detailed code and patterns.

Ensembling is what separates gold from silver. Build in layers:

1. **Seed averaging** (5+ seeds per model) — free variance reduction
2. **Weighted blending** — optimize weights on OOF predictions via scipy.optimize
3. **Multi-level stacking** — OOF predictions from Level 1 become features for Level 2 meta-learner
4. Winning solutions use 20-70+ diverse models across 2-3 stacking levels

**Diversity is key:** Vary algorithms, features, hyperparameters, preprocessing, and seeds. Low correlation between model predictions = high ensemble benefit.

**Gate check:** Ensemble CV must improve over best single model. If improvement < 0.1%, the ensemble adds complexity without value — simplify.

---

## Phase 6: Inference Optimization & Submission

For code competitions with runtime constraints, optimize inference:
- Export to ONNX: `torch.onnx.export(model, dummy, "model.onnx", dynamo=True)`
- Run with ONNX Runtime using `CUDAExecutionProvider`
- Consider INT8 quantization for further speedup

**Kaggle kernel constraints to mirror locally:**
- GPU: 1x P100 (16GB) or 2x T4 (16GB each)
- RAM: ~29 GB (GPU notebooks)
- Runtime: 9 hours (GPU), 12 hours (CPU)
- Internet: disabled during competition submission

Test with `docker run --gpus all --memory=29g --network none` to verify.

**Submission:** Validate format (correct rows, columns, no NaN, values in range), then submit via `kaggle competitions submit`.

---

## Error Recovery

| Problem | Solution |
|---|---|
| GPU OOM during training | Reduce batch size, enable gradient checkpointing, use BF16, use 8-bit optimizer |
| CV score diverges from LB | Run adversarial validation; check for temporal/group leakage |
| Package install fails | Check CUDA version compatibility; use Docker for isolation |
| Training loss explodes | Lower learning rate, check for NaN in data, add gradient clipping |
| Ensemble doesn't improve | Increase model diversity; check for highly correlated predictions |

---

## Key Principles

1. **Trust CV over public LB** — optimize CV, submit based on CV, avoid LB overfitting
2. **Split before preprocessing** — all feature engineering must respect fold boundaries
3. **Ensemble diverse models** — never rely on a single model for final submission
4. **Reproducibility always** — seed everything, lock dependencies, track every experiment with MLflow
5. **Start simple, iterate** — baseline first, then features, then models, then ensembles
