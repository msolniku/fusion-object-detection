from __future__ import annotations

import os
import sys
import json
import math
from typing import Dict, List, Any, Optional, Tuple

import torch
from PIL import Image
from tqdm import tqdm
from pycocotools.coco import COCO

PROJECT_ROOT = r"C:\learning\paper\code"
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if MODELS_DIR not in sys.path:
    sys.path.insert(0, MODELS_DIR)

from models.detr_detector import DETRDetector
from models.yolo_detector import YOLODetector
from models.proposal_fusion import ProposalFusion
from models.hard_region_selector import HardRegionSelector
from models.clip_guidance import ClipGuidance
from models.feature_extractor import FeatureExtractor

# ==========================================================
# CONFIGURATION
# ==========================================================
TRAIN_IMG_DIR = r"C:\learning\coco\train2017"
TRAIN_ANN_FILE = r"C:\learning\coco\annotations\instances_train2017.json"
OUTPUT_FILE = r"C:\learning\paper\code\data\training_data.json"

DETR_MODEL_NAME = "SenseTime/deformable-detr"
DETR_WEIGHTS = None
NUM_IMAGES = 10000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DETR_CONFIDENCE_THRESHOLD = 0.30
YOLO_CONFIDENCE_THRESHOLD = 0.25 #0.05
FUSION_IOU_THRESHOLD = 0.50
MATCH_IOU_THRESHOLD = 0.50
MAX_DETECTIONS_PER_IMAGE = 200
USE_CLIP_GUIDANCE = True

# ==========================================================
# Helper functions
# ==========================================================
def compute_iou(box1: List[float], box2: List[float]) -> float:
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h
    area1 = max(0.0, float(box1[2]) - float(box1[0])) * max(0.0, float(box1[3]) - float(box1[1]))
    area2 = max(0.0, float(box2[2]) - float(box2[0])) * max(0.0, float(box2[3]) - float(box2[1]))
    union = area1 + area2 - inter_area
    if union <= 0:
        return 0.0
    return float(inter_area / union)

def ann_to_bbox_xyxy(ann: Dict[str, Any]) -> List[float]:
    x, y, w, h = ann["bbox"]
    return [float(x), float(y), float(x + w), float(y + h)]

def sanitize_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return default

def sanitize_features(features: List[float]) -> List[float]:
    clean = []
    for v in features:
        clean.append(sanitize_float(v, 0.0))
    return clean

def get_gt_records(coco: COCO, img_id: int) -> List[Dict[str, Any]]:
    ann_ids = coco.getAnnIds(imgIds=img_id)
    anns = coco.loadAnns(ann_ids)
    gt_records = []
    for ann in anns:
        if int(ann.get("iscrowd", 0)) == 1:
            continue
        cat = coco.loadCats([ann["category_id"]])[0]
        gt_records.append(
            {
                "bbox": ann_to_bbox_xyxy(ann),
                "class": cat["name"],
                "category_id": int(ann["category_id"]),
                "matched": False,
            }
        )
    return gt_records

def greedy_match_labels(
    detections: List[Dict[str, Any]],
    gt_records: List[Dict[str, Any]],
    iou_threshold: float = 0.50,
) -> List[Dict[str, Any]]:
    detections_sorted_idx = sorted(
        range(len(detections)),
        key=lambda i: sanitize_float(detections[i].get("confidence", 0.0), 0.0),
        reverse=True,
    )
    for det in detections:
        det["label"] = 0.0
        det["matched_gt_iou"] = 0.0
        det["matched_gt_index"] = None
        det["matched_gt_category_id"] = None
    for det_idx in detections_sorted_idx:
        det = detections[det_idx]
        det_class_id = det.get("class_id") or det.get("category_id")
        det_bbox = det.get("bbox", None)
        if det_class_id is None or det_bbox is None:
            continue
        best_gt_idx = -1
        best_iou = 0.0
        for gt_idx, gt in enumerate(gt_records):
            if gt["matched"]:
                continue
            if gt["category_id"] != det_class_id:
                continue
            iou = compute_iou(det_bbox, gt["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            detections[det_idx]["label"] = 1.0
            detections[det_idx]["matched_gt_iou"] = float(best_iou)
            detections[det_idx]["matched_gt_index"] = int(best_gt_idx)
            detections[det_idx]["matched_gt_category_id"] = int(gt_records[best_gt_idx]["category_id"])
            gt_records[best_gt_idx]["matched"] = True
    return detections

def estimate_hardness_for_detection(
    det: Dict[str, Any],
    image_size: Tuple[int, int],
) -> float:
    img_w, img_h = image_size
    bbox = det.get("bbox")
    if bbox is None:
        return 0.0
    x1, y1, x2, y2 = bbox
    width = max(1.0, float(x2) - float(x1))
    height = max(1.0, float(y2) - float(y1))
    area_ratio = (width * height) / max(1.0, float(img_w * img_h))
    confidence = sanitize_float(det.get("confidence", 0.0), 0.0)
    hardness = max(0.0, 1.0 - confidence)
    if area_ratio < 0.015:
        hardness += 0.20
    if area_ratio < 0.005:
        hardness += 0.10
    return float(max(0.0, min(1.0, hardness)))

def attach_clip_scores_to_detections(
    clip_guidance, image: Image.Image, detections: List[Dict[str, Any]]
) -> None:
    if clip_guidance is None:
        for d in detections:
            d["clip_similarity_score"] = 0.0
            d["clip_difficulty_score"] = 0.0
            d["clip_best_prompt"] = ""
            d["clip_best_prompt_score"] = 0.0
        return
    for d in detections:
        try:
            out = clip_guidance.score_detection(image=image, detection=d)
            d["clip_similarity_score"] = float(out.get("similarity_score", 0.0))
            d["clip_difficulty_score"] = float(out.get("difficulty_score", 0.0))
            d["clip_best_prompt"] = out.get("best_prompt", "")
            d["clip_best_prompt_score"] = float(out.get("best_prompt_score", 0.0))
        except Exception:
            d["clip_similarity_score"] = 0.0
            d["clip_difficulty_score"] = 0.0
            d["clip_best_prompt"] = ""
            d["clip_best_prompt_score"] = 0.0


# ==========================================================
# MAIN COLLECTION (NO CROP)
# ==========================================================
def collect_training_data() -> List[Dict[str, Any]]:
    print("=" * 70)
    print("COLLECT TRAINING DATA (NO CROP: DETR + YOLO full only)")
    print("=" * 70)
    print(f"Device: {DEVICE}")
    print(f"Train images: {TRAIN_IMG_DIR}")
    print(f"Annotations: {TRAIN_ANN_FILE}")
    print(f"Output file: {OUTPUT_FILE}")
    print(f"Num images: {NUM_IMAGES}")
    print("=" * 70)

    coco = COCO(TRAIN_ANN_FILE)
    img_ids = coco.getImgIds()[:NUM_IMAGES]

    print("\nLoading models...")

    detr = DETRDetector(
        model_name=DETR_MODEL_NAME,
        weights_path=DETR_WEIGHTS,
        confidence_threshold=DETR_CONFIDENCE_THRESHOLD,
        device=DEVICE,
    )

    yolo = YOLODetector(
        model_name="yolov8l.pt",
        confidence_threshold=YOLO_CONFIDENCE_THRESHOLD,
        device=DEVICE,
        use_coco91_mapping=True,
    )

    proposal_fusion = ProposalFusion(
        iou_threshold=FUSION_IOU_THRESHOLD,
        same_class_only=True,
        confidence_boost=0.05,
        min_confidence=0.05,
    )

    clip_guidance = None
    if USE_CLIP_GUIDANCE:
        try:
            clip_guidance = ClipGuidance(device=DEVICE)
        except Exception as e:
            print(f"⚠️ CLIP disabled: {e}")
            clip_guidance = None

    hard_selector = HardRegionSelector(
        small_object_area_ratio=0.01,
        confidence_threshold=0.55,
        clip_guidance=clip_guidance,
        clip_hardness_weight=0.3,
    )

    feature_extractor = FeatureExtractor(
        clip_guidance=clip_guidance,
        device=DEVICE,
    )

    print("✅ Models loaded")

    training_samples: List[Dict[str, Any]] = []
    total_detr = 0
    total_yolo_full = 0
    total_fused = 0
    total_positive = 0
    total_negative = 0

    for img_id in tqdm(img_ids, desc="Processing images"):
        try:
            img_info = coco.loadImgs([img_id])[0]
            img_path = os.path.join(TRAIN_IMG_DIR, img_info["file_name"])
            if not os.path.exists(img_path):
                continue
            image = Image.open(img_path).convert("RGB")
            gt_records = get_gt_records(coco, img_id)

            detr_detections = detr.detect(
                image=image,
                confidence_threshold=DETR_CONFIDENCE_THRESHOLD,
            )
            total_detr += len(detr_detections)
            attach_clip_scores_to_detections(clip_guidance, image, detr_detections)

            yolo_full_detections = yolo.detect(
                image=image,
                confidence_threshold=YOLO_CONFIDENCE_THRESHOLD,
            )
            total_yolo_full += len(yolo_full_detections)
            attach_clip_scores_to_detections(clip_guidance, image, yolo_full_detections)

            all_detections = detr_detections + yolo_full_detections

            fused_detections = proposal_fusion.fuse(all_detections)
            total_fused += len(fused_detections)

            if len(fused_detections) == 0:
                continue
            fused_detections = fused_detections[:MAX_DETECTIONS_PER_IMAGE]

            for det in fused_detections:
                det["hardness_score"] = estimate_hardness_for_detection(
                    det=det,
                    image_size=image.size,
                )

            fused_detections = greedy_match_labels(
                detections=fused_detections,
                gt_records=gt_records,
                iou_threshold=MATCH_IOU_THRESHOLD,
            )

            for det in fused_detections:
                try:
                    features = feature_extractor.extract(
                        detection=det,
                        all_detections=fused_detections,
                        image=image,
                    )
                    features_list = sanitize_features(features.tolist())
                    label = float(det.get("label", 0.0))
                    sample = {
                        "features": features_list,
                        "label": label,
                        "class": det.get("class", "unknown"),
                        "class_id": int(det.get("class_id", det.get("category_id", -1))),
                        "confidence": sanitize_float(det.get("confidence", 0.0), 0.0),
                        "source": det.get("source", "unknown"),
                        "image_id": int(img_id),
                        "image_name": img_info["file_name"],
                        "bbox": [float(x) for x in det.get("bbox", [0, 0, 0, 0])],
                        "matched_gt_iou": sanitize_float(det.get("matched_gt_iou", 0.0), 0.0),
                        "matched_gt_index": det.get("matched_gt_index", None),
                        "matched_gt_category_id": det.get("matched_gt_category_id", None),
                        "hardness_score": sanitize_float(det.get("hardness_score", 0.0), 0.0),
                        "fused_from": det.get("fused_from", []),
                        "num_sources": int(det.get("num_sources", 1)),
                        "clip_similarity_score": sanitize_float(det.get("clip_similarity_score", 0.0), 0.0),
                        "clip_difficulty_score": sanitize_float(det.get("clip_difficulty_score", 0.0), 0.0),
                        "clip_best_prompt": det.get("clip_best_prompt", ""),
                        "clip_best_prompt_score": sanitize_float(det.get("clip_best_prompt_score", 0.0), 0.0),
                    }
                    training_samples.append(sample)
                    if label >= 0.5:
                        total_positive += 1
                    else:
                        total_negative += 1
                except Exception as e:
                    print(f"Feature extraction error on image {img_id}: {e}")
                    continue
        except Exception as e:
            print(f"Image {img_id} error: {e}")
            continue

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(training_samples, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print("DONE (NO CROP)")
    print("=" * 70)
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Total images processed: {len(img_ids)}")
    print(f"DETR detections         : {total_detr}")
    print(f"YOLO (full) detections  : {total_yolo_full}")
    print(f"Fused detections        : {total_fused}")
    print(f"Total samples           : {len(training_samples)}")
    print(f"Positive samples        : {total_positive}")
    print(f"Negative samples        : {total_negative}")
    print("=" * 70)

    return training_samples


if __name__ == "__main__":
    collect_training_data()