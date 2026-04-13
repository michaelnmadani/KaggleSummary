# Environment Setup Reference

Detailed setup guide for local Kaggle competition development (2025-2026).

## Recommended Tool Stack

| Category | Primary | Alternative |
|---|---|---|
| Env manager | Conda/Mamba + uv | pixi |
| GPU/CUDA | CUDA 12.6 + cuDNN 9.6 | Docker pytorch image |
| Reproducibility | Docker + DVC | conda-lock |
| Data processing | Polars (lazy mode) | DuckDB, Pandas 2.x |
| Training | PyTorch 2.7+ | PyTorch Lightning |
| Mixed precision | BF16 (autocast) | FP16 + GradScaler |
| Distributed | DDP (NCCL) | FSDP, DeepSpeed |
| Inference opt | ONNX Runtime | TensorRT |
| Experiment tracking | MLflow 3.0 | W&B |
| HP optimization | Optuna | Ray Tune |
| Config management | Hydra + OmegaConf | — |
| GPU monitoring | nvitop / gpustat | nvidia-smi |

## Full Environment Setup

### Step 1: Install Conda (Miniforge recommended)

```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh -b
~/miniforge3/bin/conda init
```

### Step 2: Create Competition Environment

```bash
# Base environment with system libraries
conda create -n kaggle python=3.11 cuda-toolkit=12.6 cudnn=9.6 -c conda-forge -y
conda activate kaggle

# Install uv for fast Python package management
pip install uv

# Core ML stack
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126

# Data processing
uv pip install polars pandas numpy scipy pyarrow

# ML models
uv pip install scikit-learn xgboost lightgbm catboost

# Deep learning ecosystem
uv pip install transformers datasets accelerate peft bitsandbytes
uv pip install segmentation-models-pytorch timm albumentations

# Experiment management
uv pip install optuna mlflow hydra-core omegaconf

# Inference optimization
uv pip install onnx onnxruntime-gpu

# AutoML and GPU-accelerated ML
uv pip install autogluon.tabular tabpfn
uv pip install --extra-index-url https://pypi.nvidia.com cuml-cu12 cudf-cu12

# Kaggle + utilities
uv pip install kaggle matplotlib seaborn tqdm rich

# Lock versions
uv pip freeze > requirements.txt
```

### Step 3: Docker Setup (for code competitions)

```dockerfile
FROM pytorch/pytorch:2.7.0-cuda12.6-cudnn9-runtime

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/
COPY checkpoints/ ./checkpoints/

# Mirror Kaggle constraints
# Memory: ~29GB RAM (GPU notebooks), 16GB GPU VRAM
# Runtime: 9 hours max (GPU), 12 hours (CPU)
# No internet access during competition submission

CMD ["python", "src/inference.py"]
```

```bash
# Build and test locally
docker build -t kaggle-submission .
docker run --gpus all --memory=29g --network none \
  -v $(pwd)/data:/data -v $(pwd)/submissions:/submissions \
  kaggle-submission
```

### Step 4: Kaggle API Configuration

```bash
# Download API key from kaggle.com > Account > Create Legacy API Key
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Test connection
kaggle competitions list

# Download competition data
kaggle competitions download -c <competition-name> -p ./data/raw/
unzip ./data/raw/*.zip -d ./data/raw/
```

## GPU Memory Management

### Monitoring Tools

```bash
# Real-time GPU monitoring
pip install gpustat nvitop
gpustat -cp --watch      # simple view
nvitop                   # detailed interactive view

# One-shot check
nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv
```

### Memory Optimization Techniques

```python
# 1. Mixed precision (saves ~50% GPU memory)
with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
    output = model(input)

# 2. Gradient checkpointing (saves ~50% more, costs ~20% compute)
model.gradient_checkpointing_enable()

# 3. 8-bit optimizer (saves ~75% optimizer memory)
import bitsandbytes as bnb
optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=2e-5)

# 4. Gradient accumulation (simulate larger batch)
effective_batch_size = micro_batch_size * grad_accum_steps

# 5. Memory cleanup between stages
import gc
gc.collect()
torch.cuda.empty_cache()
```

### Memory Budget Guide

| GPU | VRAM | Max Model (FP32) | Max Model (BF16) | Max Model (QLoRA 4-bit) |
|---|---|---|---|---|
| T4 | 16 GB | ~400M params | ~800M params | ~7B params |
| RTX 3090 | 24 GB | ~600M params | ~1.2B params | ~13B params |
| RTX 4090 | 24 GB | ~600M params | ~1.2B params | ~13B params |
| A100 | 40/80 GB | ~2B/4B params | ~4B/8B params | ~33B/65B params |

## Experiment Tracking Setup

### MLflow (recommended for local work)

```bash
# Start MLflow UI
mlflow ui --port 5000 &
# Access at http://localhost:5000
```

```python
import mlflow

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("my-competition")

with mlflow.start_run(run_name="xgb-v1"):
    mlflow.log_params({"lr": 0.05, "max_depth": 6, "n_estimators": 3000})
    mlflow.log_metric("cv_rmse", 0.1234)
    mlflow.log_metric("lb_rmse", 0.1256)
    mlflow.log_artifact("submissions/sub_v1.csv")
    mlflow.log_artifact("configs/experiment/v1.yaml")
```

### Hydra Config Management

```yaml
# configs/default.yaml
seed: 42
n_folds: 5
competition: "my-competition"

data:
  raw_dir: ./data/raw
  processed_dir: ./data/processed
  target_col: target

model:
  type: lightgbm
  params:
    learning_rate: 0.05
    num_leaves: 31
    n_estimators: 3000

training:
  early_stopping_rounds: 50
  use_gpu: true
```

```python
import hydra
from omegaconf import DictConfig

@hydra.main(config_path="configs", config_name="default", version_base=None)
def main(cfg: DictConfig):
    seed_everything(cfg.seed)
    # ... training logic using cfg.model.params, etc.
```

### Optuna + MLflow Integration

```python
import optuna
from optuna_integration import MLflowCallback  # pip install optuna-integration[mlflow]

mlflow_callback = MLflowCallback(
    tracking_uri="http://localhost:5000",
    metric_name="cv_score",
)

study = optuna.create_study(direction="minimize")
study.optimize(objective, n_trials=100, callbacks=[mlflow_callback])
```

## Data Processing with Polars

```python
import polars as pl

# Lazy mode for large datasets (only materializes what's needed)
df = pl.scan_parquet("data/raw/train.parquet")

# Feature engineering in lazy mode
df = df.with_columns([
    pl.col("value").mean().over("group").alias("group_mean"),
    pl.col("value").std().over("group").alias("group_std"),
    pl.col("category").count().over("category").alias("cat_freq"),
])

# Materialize only when needed
result = df.collect()

# Convert to PyTorch tensors
tensor = torch.tensor(result.select(feature_cols).to_numpy(), dtype=torch.float32)
```
