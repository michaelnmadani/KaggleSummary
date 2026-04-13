# Deep Learning Recipes for Kaggle

Proven architectures and training recipes from 2024-2026 winning solutions.

## Computer Vision

### Image Classification

**Architecture Selection:**
| Dataset Size | Recommended | Params | Notes |
|---|---|---|---|
| <10K images | EfficientNet-B0/B1 | 5-8M | Best accuracy/param ratio |
| 10K-100K | EfficientNet-B3/B4 | 12-19M | Good balance |
| >100K | ConvNeXt-Tiny/Small | 28-50M | Modern CNN, ViT-level accuracy |
| Pre-trained needed | DINOv2 ViT | Various | Best transfer learning |
| Competition-grade | EVA-02 Large | 304M | Strong ViT with masked image modeling |

**Use `timm` for all pretrained models:**
```python
import timm
model = timm.create_model("eva02_large_patch14_448", pretrained=True, num_classes=n_classes)
# Or: convnext_tiny, efficientnet_b4, convnextv2_base, etc.
model = torch.compile(model)  # 20-50% speedup on PyTorch 2.x
```

**Training Recipe:**
```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

train_transform = A.Compose([
    A.RandomResizedCrop(height=224, width=224, scale=(0.8, 1.0)),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=30, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.3),
    A.CoarseDropout(num_holes_range=(4, 8), hole_height_range=(16, 32), hole_width_range=(16, 32), p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])

val_transform = A.Compose([
    A.Resize(height=224, width=224),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
])
```

**CutMix / MixUp (inline during training):**
```python
def cutmix(images, labels, alpha=1.0):
    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(images.size(0))
    bbx1, bby1, bbx2, bby2 = rand_bbox(images.size(), lam)
    images[:, :, bbx1:bbx2, bby1:bby2] = images[rand_index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(-1) * images.size(-2)))
    labels_mixed = lam * labels + (1 - lam) * labels[rand_index]
    return images, labels_mixed
```

**Test-Time Augmentation (TTA):**
```python
def predict_with_tta(model, image, n_augments=5):
    preds = []
    preds.append(model(val_transform(image)))  # original
    preds.append(model(val_transform(A.HorizontalFlip(p=1.0)(image=image)["image"])))
    preds.append(model(val_transform(A.VerticalFlip(p=1.0)(image=image)["image"])))
    # Add more transforms as needed
    return np.mean(preds, axis=0)
```

**Progressive Resizing:**
1. Train at 128x128 for 5 epochs (fast convergence)
2. Fine-tune at 224x224 for 10 epochs (learn fine details)
3. Fine-tune at 384x384 for 3 epochs (final resolution)
Reduce learning rate by 2-5x at each resolution increase.

### Image Segmentation

**Architecture:** U-Net with EfficientNet/ConvNeXt encoder (via `segmentation_models_pytorch`)

```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="efficientnet-b4",
    encoder_weights="imagenet",
    in_channels=3,
    classes=1,  # binary segmentation
)
```

**Loss functions for segmentation:**
```python
# Dice + BCE combo (most popular in winning solutions)
dice_loss = smp.losses.DiceLoss(mode="binary")
bce_loss = smp.losses.SoftBCEWithLogitsLoss()
loss = 0.5 * dice_loss(pred, mask) + 0.5 * bce_loss(pred, mask)
```

## NLP / Text

### Text Classification with DeBERTa

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer

model_name = "microsoft/deberta-v3-large"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=n_classes)

training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,
    num_train_epochs=5,
    warmup_ratio=0.1,
    weight_decay=0.01,
    fp16=True,
    gradient_checkpointing=True,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="mlflow",
)
```

### Adversarial Weight Perturbation (AWP)

Key NLP winning technique — adds perturbations to model weights during training:

```python
class AWP:
    def __init__(self, model, optimizer, adv_lr=1e-4, adv_eps=1e-2):
        self.model = model
        self.optimizer = optimizer
        self.adv_lr = adv_lr
        self.adv_eps = adv_eps
        self.backup = {}

    def attack_step(self):
        e = 1e-6
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    r_at = self.adv_lr * param.grad / (norm + e)
                    param.data.add_(r_at)
                    param.data = torch.min(
                        torch.max(param.data, self.backup[name] - self.adv_eps),
                        self.backup[name] + self.adv_eps
                    )

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}
```

### Pseudo-Labeling

```python
# 1. Train initial model on labeled data
model.fit(X_train, y_train)

# 2. Predict on unlabeled/test data
pseudo_labels = model.predict(X_unlabeled)
confidence = model.predict_proba(X_unlabeled).max(axis=1)

# 3. Select high-confidence predictions
mask = confidence > 0.95
X_pseudo = X_unlabeled[mask]
y_pseudo = pseudo_labels[mask]

# 4. Retrain with combined data
X_combined = np.vstack([X_train, X_pseudo])
y_combined = np.concatenate([y_train, y_pseudo])
model.fit(X_combined, y_combined)
```

### QLoRA Fine-tuning for DeBERTa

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
# DeBERTa uses query_proj/key_proj/value_proj (NOT q_proj/k_proj/v_proj)
lora_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["query_proj", "key_proj", "value_proj", "dense"],
    task_type="SEQ_CLS",
)
model = get_peft_model(model, lora_config)
```

## Time Series

### Modern Architectures (2025-2026)

| Architecture | Best For | Notes |
|---|---|---|
| Temporal Fusion Transformer | Multi-horizon with covariates | Interpretable attention |
| PatchTST | Long-horizon univariate/multivariate | Patch-based transformer |
| BiLSTM (stacked) | General purpose, ensemble component | Still competitive |
| TimesFM / Chronos | Zero-shot forecasting | Foundation models |
| GBDT + lag features | Feature-rich tabular time series | Often wins combined |

Use `neuralforecast` or `pytorch-forecasting` for TFT/PatchTST implementations.

### Bidirectional LSTM (Ensemble Component)

```python
class BiLSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, n_layers=2, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim, hidden_dim, n_layers,
            batch_first=True, bidirectional=True, dropout=dropout
        )
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.dropout(lstm_out[:, -1, :])  # last timestep
        return self.fc(out)
```

### Time Series Feature Engineering

```python
def create_ts_features(df, target_col, lags=[1, 7, 14, 28], windows=[7, 14, 28]):
    for lag in lags:
        df[f"lag_{lag}"] = df[target_col].shift(lag)

    for window in windows:
        df[f"rolling_mean_{window}"] = df[target_col].shift(1).rolling(window).mean()
        df[f"rolling_std_{window}"] = df[target_col].shift(1).rolling(window).std()
        df[f"rolling_min_{window}"] = df[target_col].shift(1).rolling(window).min()
        df[f"rolling_max_{window}"] = df[target_col].shift(1).rolling(window).max()

    # Calendar features
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    df["quarter"] = df.index.quarter
    df["is_weekend"] = df.index.dayofweek.isin([5, 6]).astype(int)

    return df
```

## Training Utilities

### Learning Rate Scheduling

```python
# Cosine annealing with warmup (most popular in winning solutions)
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR

# Option 1: Cosine with warm restarts
scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-7)

# Option 2: OneCycleLR (fastest convergence)
scheduler = OneCycleLR(optimizer, max_lr=1e-3, steps_per_epoch=len(dataloader),
                       epochs=n_epochs, pct_start=0.1)
```

### Checkpoint Management

```python
def save_checkpoint(model, optimizer, scheduler, epoch, best_score, path):
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "best_score": best_score,
        "rng_state": torch.random.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
        "np_rng_state": np.random.get_state(),
    }, path)

def load_checkpoint(model, optimizer, scheduler, path):
    ckpt = torch.load(path, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    torch.random.set_rng_state(ckpt["rng_state"])
    return ckpt["epoch"], ckpt["best_score"]
```

### DataLoader Configuration

```python
import os
from torch.utils.data import DataLoader

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=os.cpu_count() // 2,
    pin_memory=True,
    persistent_workers=True,
    prefetch_factor=2,
    drop_last=True,
)
```
