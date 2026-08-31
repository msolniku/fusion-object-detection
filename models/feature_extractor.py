from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch


class FeatureExtractor:
    """
    Build a fixed-length feature vector for each detection.

    Output feature dimension: 17

    Feature layout:
        1.  confidence
        2.  is_detr
        3.  is_yolo
        4.  is_fusion
        5.  width_norm
        6.  height_norm
        7.  area_norm
        8.  aspect_ratio
        9.  center_x_norm
        10. center_y_norm
        11. max_iou
        12. overlap_count_norm
        13. same_class_support_norm
        14. hardness_score
        15. clip_similarity_score
        16. clip_difficulty_score
        17. num_sources_norm
    """

    def __init__(
        self,
        clip_guidance=None,
        device: str = "cuda",
    ):
        self.clip_guidance = clip_guidance
        self.device = device

    @staticmethod
    def calculate_iou(
        box_a: List[float],
        box_b: List[float],
    ) -> float:
        x1 = max(float(box_a[0]), float(box_b[0]))
        y1 = max(float(box_a[1]), float(box_b[1]))
        x2 = min(float(box_a[2]), float(box_b[2]))
        y2 = min(float(box_a[3]), float(box_b[3]))

        inter_w = max(0.0, x2 - x1)
        inter_h = max(0.0, y2 - y1)
        intersection = inter_w * inter_h

        area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
            0.0, float(box_a[3]) - float(box_a[1])
        )
        area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
            0.0, float(box_b[3]) - float(box_b[1])
        )

        union = area_a + area_b - intersection
        if union <= 0:
            return 0.0

        return float(intersection / union)

    @staticmethod
    def _safe_bbox(bbox: List[float]) -> List[float]:
        x1, y1, x2, y2 = bbox
        x1 = float(x1)
        y1 = float(y1)
        x2 = float(x2)
        y2 = float(y2)

        if x2 < x1:
            x1, x2 = x2, x1
        if y2 < y1:
            y1, y2 = y2, y1

        return [x1, y1, x2, y2]

    @staticmethod
    def _clamp(v: float, lo: float, hi: float) -> float:
        return max(lo, min(v, hi))

    def _get_clip_scores(
        self,
        image,
        detection: Dict[str, Any],
    ) -> Tuple[float, float]:
        if self.clip_guidance is None:
            return 0.0, 0.0

        try:
            class_name = detection.get("class", None)
            bbox = detection.get("bbox", None)

            if bbox is None:
                return 0.0, 0.0

            result = self.clip_guidance.score_region(
                image=image,
                bbox=bbox,
                class_name=class_name if isinstance(class_name, str) else None,
            )

            similarity = float(result.get("similarity_score", 0.0))
            difficulty = float(result.get("difficulty_score", 0.0))
            return similarity, difficulty

        except Exception:
            return 0.0, 0.0

    def _source_flags(self, source: str) -> Tuple[float, float, float]:
        source = (source or "").lower()
        is_detr = 1.0 if source == "detr" else 0.0
        is_yolo = 1.0 if source == "yolo" else 0.0
        is_fusion = 1.0 if source == "fusion" else 0.0
        return is_detr, is_yolo, is_fusion

    def extract(
        self,
        detection: Dict[str, Any],
        all_detections: List[Dict[str, Any]],
        image,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        if image_size is None:
            image_size = image.size

        img_w, img_h = image_size
        if img_w <= 0 or img_h <= 0:
            raise ValueError("Invalid image size.")

        bbox = detection.get("bbox", None)
        if bbox is None:
            raise ValueError("Detection is missing 'bbox'.")

        bbox = self._safe_bbox(bbox)
        x1, y1, x2, y2 = bbox

        width = max(1.0, x2 - x1)
        height = max(1.0, y2 - y1)
        area = width * height
        image_area = float(img_w * img_h)

        width_norm = self._clamp(width / img_w, 0.0, 1.0)
        height_norm = self._clamp(height / img_h, 0.0, 1.0)
        area_norm = self._clamp(area / image_area, 0.0, 1.0)

        aspect_ratio = min(width / height, height / width)
        aspect_ratio = self._clamp(aspect_ratio, 0.0, 1.0)

        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        center_x_norm = self._clamp(center_x / img_w, 0.0, 1.0)
        center_y_norm = self._clamp(center_y / img_h, 0.0, 1.0)

        confidence = self._clamp(float(detection.get("confidence", 0.0)), 0.0, 1.0)

        source = str(detection.get("source", "unknown"))
        is_detr, is_yolo, is_fusion = self._source_flags(source)

        max_iou = 0.0
        overlap_count = 0
        same_class_support = 0

        det_class = detection.get("class", None)

        for other in all_detections:
            if other is detection:
                continue

            other_bbox = other.get("bbox", None)
            if other_bbox is None:
                continue

            iou = self.calculate_iou(bbox, other_bbox)
            max_iou = max(max_iou, iou)

            if iou > 0.30:
                overlap_count += 1
                if det_class is not None and other.get("class", None) == det_class:
                    same_class_support += 1

        overlap_count_norm = self._clamp(overlap_count / 10.0, 0.0, 1.0)
        same_class_support_norm = self._clamp(same_class_support / 5.0, 0.0, 1.0)

        if "hardness_score" in detection:
            hardness_score = self._clamp(float(detection.get("hardness_score", 0.0)), 0.0, 1.0)
        else:
            hardness_score = 0.0
            if confidence < 0.55:
                hardness_score += 0.35
            if area_norm < 0.015:
                hardness_score += 0.25
            if max_iou < 0.10:
                hardness_score += 0.20
            if overlap_count >= 2:
                hardness_score += 0.20
            hardness_score = self._clamp(hardness_score, 0.0, 1.0)

        clip_similarity, clip_difficulty = self._get_clip_scores(image, detection)

        num_sources = float(detection.get("num_sources", 1))
        # Fix: Normalization with a maximum of 3 sources
        num_sources_norm = self._clamp(num_sources / 3.0, 0.0, 1.0)

        features = [
            confidence,
            is_detr,
            is_yolo,
            is_fusion,
            width_norm,
            height_norm,
            area_norm,
            aspect_ratio,
            center_x_norm,
            center_y_norm,
            max_iou,
            overlap_count_norm,
            same_class_support_norm,
            hardness_score,
            clip_similarity,
            clip_difficulty,
            num_sources_norm,
        ]

        return torch.tensor(features, dtype=torch.float32)