from __future__ import annotations

import os
import json
import random
from collections import defaultdict
from typing import Dict, List, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from tqdm import tqdm

# ----------------------------------------------------------
# Make imports work both from project root and from /models
# ----------------------------------------------------------
PROJECT_ROOT = r"C:\learning\paper\code"                     # <--- path changed
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

import sys
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)
if MODELS_DIR not in sys.path:
    sys.path.append(MODELS_DIR)

from models.refinement_network import RefinementNetwork


# ==========================================================
# SETTINGS (all paths updated)
# ==========================================================
DATA_FILE = r"C:\learning\paper\code\data\training_data.json"                # <--- path changed
MODEL_SAVE_PATH = r"C:\learning\paper\code\trained_models\refiner_best.pth"   # <--- path changed
STATS_SAVE_PATH = r"C:\learning\paper\code\trained_models\refiner_stats.json" # <--- path changed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SEED = 42
TRAIN_RATIO = 0.80
BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 8

# If your samples are highly imbalanced, this helps
USE_WEIGHTED_SAMPLER = True

# Optional feature normalization
NORMALIZE_FEATURES = True

# Additional weight for small object samples (in addition to class weight)
SMALL_OBJECT_AREA_THRESH = 0.015   # normalized area less than this = small object
SMALL_OBJECT_WEIGHT_FACTOR = 2.0   # weight increase factor for small objects


# ==========================================================
# REPRODUCIBILITY
# ==========================================================
def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ==========================================================
# DATASET
# ==========================================================
class DetectionDataset(Dataset):
    def __init__(
        self,
        samples: List[Dict[str, Any]],
        feature_mean: torch.Tensor | None = None,
        feature_std: torch.Tensor | None = None,
        normalize: bool = False,
    ):
        self.samples = samples
        self.feature_mean = feature_mean
        self.feature_std = feature_std
        self.normalize = normalize

        if self.normalize and (self.feature_mean is None or self.feature_std is None):
            raise ValueError("Normalization requested but feature_mean/feature_std are None.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]

        features = torch.tensor(item["features"], dtype=torch.float32)
        label = torch.tensor(item["label"], dtype=torch.float32)

        if self.normalize:
            features = (features - self.feature_mean) / self.feature_std

        return features, label


# ==========================================================
# LOAD JSON
# ==========================================================
def load_samples_from_json(data_file: str) -> List[Dict[str, Any]]:
    print(f"\n📂 Loading samples from: {data_file}")

    if not os.path.exists(data_file):
        raise FileNotFoundError(f"Data file not found: {data_file}")

    with open(data_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Training JSON must contain a list of samples.")

    samples = []
    for item in data:
        if "features" not in item or "label" not in item:
            continue

        features = item["features"]
        label = float(item["label"])

        # basic validation
        if not isinstance(features, list) or len(features) == 0:
            continue

        # Extract area_norm from features (index 7 in FeatureExtractor)
        # If not present, can also compute from bbox, but simplest:
        # area_norm = features[6] (because features[6] is area_norm)
        area_norm = features[6] if len(features) > 6 else 0.0

        samples.append(
            {
                **item,
                "features": [float(x) for x in features],
                "label": 1.0 if label >= 0.5 else 0.0,
                "area_norm": area_norm,
            }
        )

    if len(samples) == 0:
        raise ValueError("No valid samples found in JSON.")

    feature_dim = len(samples[0]["features"])
    print(f"   Loaded {len(samples)} samples")
    print(f"   Feature dimension: {feature_dim}")

    # ensure consistent feature lengths
    bad = [s for s in samples if len(s["features"]) != feature_dim]
    if bad:
        raise ValueError("Inconsistent feature dimensions found in dataset.")

    return samples


# ==========================================================
# SPLIT BY IMAGE ID
# ==========================================================
def split_train_val_by_image(
    samples: List[Dict[str, Any]],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Split samples at image level to avoid leakage.
    """
    image_to_samples = defaultdict(list)
    for s in samples:
        image_to_samples[int(s["image_id"])].append(s)

    image_ids = list(image_to_samples.keys())
    rng = random.Random(seed)
    rng.shuffle(image_ids)

    split_idx = int(len(image_ids) * train_ratio)
    train_image_ids = set(image_ids[:split_idx])
    val_image_ids = set(image_ids[split_idx:])

    train_samples = []
    val_samples = []

    for img_id, s_list in image_to_samples.items():
        if img_id in train_image_ids:
            train_samples.extend(s_list)
        else:
            val_samples.extend(s_list)

    return train_samples, val_samples


# ==========================================================
# FEATURE NORMALIZATION STATS
# ==========================================================
def compute_feature_stats(samples: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor]:
    feats = torch.tensor([s["features"] for s in samples], dtype=torch.float32)
    mean = feats.mean(dim=0)
    std = feats.std(dim=0)
    # Prevent division by zero: if std is less than 1e-6, set it to 1
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return mean, std


# ==========================================================
# METRICS
# ==========================================================
def binary_metrics_from_logits_or_probs(
    probs: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    preds = (probs >= threshold).float()

    tp = ((preds == 1) & (labels == 1)).sum().item()
    tn = ((preds == 0) & (labels == 0)).sum().item()
    fp = ((preds == 1) & (labels == 0)).sum().item()
    fn = ((preds == 0) & (labels == 1)).sum().item()

    eps = 1e-12
    acc = (tp + tn) / max(eps, tp + tn + fp + fn)
    prec = tp / max(eps, tp + fp)
    rec = tp / max(eps, tp + fn)
    f1 = 2 * prec * rec / max(eps, prec + rec)

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


# ==========================================================
# EVALUATION
# ==========================================================
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
) -> Dict[str, float]:
    model.eval()

    total_loss = 0.0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for features, labels in loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(features)
            loss = criterion(outputs, labels)

            total_loss += float(loss.item())

            all_probs.append(outputs.detach().cpu())
            all_labels.append(labels.detach().cpu())

    avg_loss = total_loss / max(1, len(loader))

    if all_probs:
        probs = torch.cat(all_probs, dim=0)
        labels = torch.cat(all_labels, dim=0)
        metrics = binary_metrics_from_logits_or_probs(probs, labels, threshold=0.5)
    else:
        metrics = {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0.0,
            "tn": 0.0,
            "fp": 0.0,
            "fn": 0.0,
        }

    metrics["loss"] = float(avg_loss)
    return metrics


# ==========================================================
# WEIGHTED SAMPLER (with additional weight for small objects)
# ==========================================================
def make_weighted_sampler(
    train_samples: List[Dict[str, Any]],
    small_object_weight: float = SMALL_OBJECT_WEIGHT_FACTOR,
    small_area_thresh: float = SMALL_OBJECT_AREA_THRESH,
) -> WeightedRandomSampler:
    """
    Combine class weight (positive/negative) and small object weight.
    Each sample final weight = class_weight * (small_factor if area_norm < threshold)
    """
    labels = torch.tensor([float(s["label"]) for s in train_samples], dtype=torch.float32)
    pos_count = max(1.0, float((labels == 1).sum().item()))
    neg_count = max(1.0, float((labels == 0).sum().item()))

    weights = []
    for i, s in enumerate(train_samples):
        y = float(s["label"])
        # Inverse frequency class weight
        if y >= 0.5:
            class_weight = neg_count / (pos_count + neg_count)
        else:
            class_weight = pos_count / (pos_count + neg_count)
        
        # Additional weight for small objects
        area_norm = s.get("area_norm", 1.0)
        if y >= 0.5 and area_norm < small_area_thresh:
            class_weight *= small_object_weight
            # optionally, also increase weight for negative small? not needed.
        
        weights.append(class_weight)
    
    weights_tensor = torch.tensor(weights, dtype=torch.double)
    sampler = WeightedRandomSampler(
        weights=weights_tensor,
        num_samples=len(weights_tensor),
        replacement=True,
    )
    return sampler


# ==========================================================
# TRAINING
# ==========================================================
def train_refiner() -> nn.Module:
    print("=" * 70)
    print("TRAIN REFINER")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Data file: {DATA_FILE}")
    print(f"Model save path: {MODEL_SAVE_PATH}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Normalize features: {NORMALIZE_FEATURES}")
    print(f"Small object weight factor: {SMALL_OBJECT_WEIGHT_FACTOR}")
    print("=" * 70)

    set_seed(SEED)

    samples = load_samples_from_json(DATA_FILE)

    train_samples, val_samples = split_train_val_by_image(
        samples=samples,
        train_ratio=TRAIN_RATIO,
        seed=SEED,
    )

    print(f"\nTrain samples: {len(train_samples)}")
    print(f"Val samples  : {len(val_samples)}")

    if len(train_samples) == 0 or len(val_samples) == 0:
        raise ValueError("Train/val split produced empty set. Check dataset size.")

    feature_dim = len(train_samples[0]["features"])
    print(f"Feature dim  : {feature_dim}")

    # Compute normalization stats from train only
    feature_mean = None
    feature_std = None
    if NORMALIZE_FEATURES:
        feature_mean, feature_std = compute_feature_stats(train_samples)
        print("Feature normalization stats computed from train split.")

    train_dataset = DetectionDataset(
        train_samples,
        feature_mean=feature_mean,
        feature_std=feature_std,
        normalize=NORMALIZE_FEATURES,
    )
    val_dataset = DetectionDataset(
        val_samples,
        feature_mean=feature_mean,
        feature_std=feature_std,
        normalize=NORMALIZE_FEATURES,
    )

    if USE_WEIGHTED_SAMPLER:
        sampler = make_weighted_sampler(train_samples)
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=torch.cuda.is_available(),
        )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = RefinementNetwork(input_dim=feature_dim).to(DEVICE)

    # Since the model already outputs sigmoid probabilities, use BCELoss.
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # Optional LR scheduler - removed 'verbose' argument for PyTorch>=2.0 compatibility
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = -1
    patience_counter = 0

    history = []

    for epoch in range(EPOCHS):
        model.train()

        running_loss = 0.0
        train_probs = []
        train_labels = []

        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")

        for features, labels in loop:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += float(loss.item())
            train_probs.append(outputs.detach().cpu())
            train_labels.append(labels.detach().cpu())

            loop.set_postfix(loss=float(loss.item()))

        avg_train_loss = running_loss / max(1, len(train_loader))
        train_probs_t = torch.cat(train_probs, dim=0) if train_probs else torch.tensor([])
        train_labels_t = torch.cat(train_labels, dim=0) if train_labels else torch.tensor([])
        train_metrics = binary_metrics_from_logits_or_probs(train_probs_t, train_labels_t)

        val_metrics = evaluate(model, val_loader, criterion)
        scheduler.step(val_metrics["loss"])

        print("\n" + "-" * 70)
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print(f"Train Loss : {avg_train_loss:.4f}")
        print(
            f"Train Acc  : {train_metrics['accuracy']:.4f} | "
            f"Prec: {train_metrics['precision']:.4f} | "
            f"Rec: {train_metrics['recall']:.4f} | "
            f"F1: {train_metrics['f1']:.4f}"
        )
        print(
            f"Val Loss   : {val_metrics['loss']:.4f} | "
            f"Acc: {val_metrics['accuracy']:.4f} | "
            f"Prec: {val_metrics['precision']:.4f} | "
            f"Rec: {val_metrics['recall']:.4f} | "
            f"F1: {val_metrics['f1']:.4f}"
        )
        print("-" * 70)

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": avg_train_loss,
                "train_accuracy": train_metrics["accuracy"],
                "train_precision": train_metrics["precision"],
                "train_recall": train_metrics["recall"],
                "train_f1": train_metrics["f1"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_precision": val_metrics["precision"],
                "val_recall": val_metrics["recall"],
                "val_f1": val_metrics["f1"],
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        improved = False
        if val_metrics["f1"] > best_val_f1:
            improved = True
        elif val_metrics["f1"] == best_val_f1 and val_metrics["loss"] < best_val_loss:
            improved = True

        if improved:
            best_val_f1 = val_metrics["f1"]
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch + 1
            patience_counter = 0

            os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
            torch.save(model.state_dict(), MODEL_SAVE_PATH)

            # Save normalization stats alongside the model
            stats = {
                "feature_dim": feature_dim,
                "normalize_features": NORMALIZE_FEATURES,
                "feature_mean": feature_mean.tolist() if feature_mean is not None else None,
                "feature_std": feature_std.tolist() if feature_std is not None else None,
                "best_epoch": best_epoch,
                "best_val_f1": best_val_f1,
                "best_val_loss": best_val_loss,
                "train_samples": len(train_samples),
                "val_samples": len(val_samples),
                "seed": SEED,
                "small_object_weight_factor": SMALL_OBJECT_WEIGHT_FACTOR,
                "small_object_area_thresh": SMALL_OBJECT_AREA_THRESH,
                "history": history,
            }

            os.makedirs(os.path.dirname(STATS_SAVE_PATH), exist_ok=True)
            with open(STATS_SAVE_PATH, "w", encoding="utf-8") as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)

            print(f"✅ Best model saved at epoch {best_epoch}")

        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"🛑 Early stopping triggered after {EARLY_STOPPING_PATIENCE} bad epochs.")
                break

    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"Best epoch   : {best_epoch}")
    print(f"Best val F1  : {best_val_f1:.4f}")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Saved model  : {MODEL_SAVE_PATH}")
    print(f"Saved stats  : {STATS_SAVE_PATH}")
    print("=" * 70)

    return model


# ==========================================================
# MAIN
# ==========================================================
if __name__ == "__main__":
    train_refiner()