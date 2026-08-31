from __future__ import annotations

from typing import List, Dict, Any, Tuple, Optional


class HardRegionSelector:
    """
    Select hard regions based on:
    - low confidence
    - small object
    - detector disagreement (only if at least 2 sources exist)
    - crowded overlap
    - CLIP difficulty (optional)

    NOTE: No crop_bbox is generated anymore.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.55,
        disagreement_iou: float = 0.30,
        small_object_area_ratio: float = 0.01,
        clip_guidance=None,
        clip_hardness_weight: float = 0.3,
    ):
        self.confidence_threshold = confidence_threshold
        self.disagreement_iou = disagreement_iou
        self.small_object_area_ratio = small_object_area_ratio
        self.clip_guidance = clip_guidance
        self.clip_hardness_weight = clip_hardness_weight

    @staticmethod
    def calculate_iou(box_a: List[float], box_b: List[float]) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        inter_w = max(0.0, x2 - x1)
        inter_h = max(0.0, y2 - y1)
        intersection = inter_w * inter_h

        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])

        union = area_a + area_b - intersection
        if union <= 0:
            return 0.0
        return intersection / union

    @staticmethod
    def _bbox_area(bbox: List[float]) -> float:
        return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])

    @staticmethod
    def _clamp_bbox(
        bbox: List[float],
        image_width: int,
        image_height: int,
    ) -> List[float]:
        x1 = max(0.0, min(float(bbox[0]), float(image_width - 1)))
        y1 = max(0.0, min(float(bbox[1]), float(image_height - 1)))
        x2 = max(0.0, min(float(bbox[2]), float(image_width)))
        y2 = max(0.0, min(float(bbox[3]), float(image_height)))

        if x2 <= x1:
            x2 = min(float(image_width), x1 + 1.0)
        if y2 <= y1:
            y2 = min(float(image_height), y1 + 1.0)

        return [x1, y1, x2, y2]

    def is_small_object(
        self,
        bbox: List[float],
        image_width: int,
        image_height: int,
    ) -> bool:
        obj_area = self._bbox_area(bbox)
        img_area = float(image_width * image_height)
        if img_area <= 0:
            return False
        ratio = obj_area / img_area
        return ratio < self.small_object_area_ratio

    def has_low_confidence(self, detection: Dict[str, Any]) -> bool:
        return float(detection.get("confidence", 0.0)) < self.confidence_threshold

    def has_detector_disagreement(
        self,
        detection: Dict[str, Any],
        all_detections: List[Dict[str, Any]],
    ) -> bool:
        det_class = detection.get("class", None)
        det_source = detection.get("source", None)
        det_bbox = detection.get("bbox", None)

        if det_class is None or det_source is None or det_bbox is None:
            return False

        sources = {d.get("source") for d in all_detections if d.get("source")}
        if len(sources) <= 1:
            return False

        for other in all_detections:
            if other is detection:
                continue
            if other.get("source", None) == det_source:
                continue
            if other.get("class", None) != det_class:
                continue
            other_bbox = other.get("bbox", None)
            if other_bbox is None:
                continue
            iou = self.calculate_iou(det_bbox, other_bbox)
            if iou >= self.disagreement_iou:
                return False
        return True

    def crowding_score(
        self,
        detection: Dict[str, Any],
        all_detections: List[Dict[str, Any]],
    ) -> int:
        det_bbox = detection.get("bbox", None)
        if det_bbox is None:
            return 0
        count = 0
        crowd_iou_threshold = self.disagreement_iou * 0.5
        for other in all_detections:
            if other is detection:
                continue
            other_bbox = other.get("bbox", None)
            if other_bbox is None:
                continue
            iou = self.calculate_iou(det_bbox, other_bbox)
            if iou > crowd_iou_threshold:
                count += 1
        return count

    def select_regions(
        self,
        detections: List[Dict[str, Any]],
        image=None,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> List[Dict[str, Any]]:
        if image_size is None:
            if image is None:
                raise ValueError("Provide either `image` or `image_size`.")
            image_size = image.size

        image_width, image_height = image_size
        hard_regions = []

        for det in detections:
            bbox = det.get("bbox")
            if bbox is None:
                continue
            bbox = self._clamp_bbox(bbox, image_width, image_height)

            reasons = []

            if self.has_low_confidence(det):
                reasons.append("low_confidence")

            if self.is_small_object(bbox, image_width, image_height):
                reasons.append("small_object")

            if self.has_detector_disagreement(det, detections):
                reasons.append("detector_disagreement")

            crowd_count = self.crowding_score(det, detections)
            if crowd_count >= 2:
                reasons.append("crowded_region")

            if not reasons:
                continue

            hardness_score = 0.0
            conf = float(det.get("confidence", 0.0))
            hardness_score += max(0.0, 1.0 - conf)

            if "small_object" in reasons:
                hardness_score += 0.25
            if "detector_disagreement" in reasons:
                hardness_score += 0.35
            if "crowded_region" in reasons:
                hardness_score += min(0.25, crowd_count * 0.05)

            hardness_score = min(1.0, hardness_score)

            if self.clip_guidance is not None and image is not None:
                try:
                    clip_result = self.clip_guidance.score_region(
                        image=image,
                        bbox=bbox,
                        class_name=det.get("class", None),
                    )
                    clip_hardness = float(clip_result.get("difficulty_score", 0.0))
                    hardness_score = (1.0 - self.clip_hardness_weight) * hardness_score + \
                                     self.clip_hardness_weight * clip_hardness
                    if clip_hardness > 0.5:
                        reasons.append("clip_hard")
                except Exception:
                    pass

            sources = []
            if "fused_from" in det and isinstance(det["fused_from"], list):
                sources = list(det["fused_from"])
            else:
                src = det.get("source", None)
                if src is not None:
                    sources = [src]

            hard_regions.append(
                {
                    "bbox": bbox,
                    "class": det.get("class", "unknown"),
                    "confidence": float(det.get("confidence", 0.0)),
                    "source": det.get("source", "unknown"),
                    "sources": sources,
                    "reasons": reasons,
                    "hardness_score": float(max(0.0, min(1.0, hardness_score))),
                    "is_noise": bool(det.get("is_noise", False)),
                }
            )

        hard_regions.sort(key=lambda r: r["hardness_score"], reverse=True)
        return hard_regions

    def select(
        self,
        detections: List[Dict[str, Any]],
        image=None,
        image_size: Optional[Tuple[int, int]] = None,
    ) -> List[Dict[str, Any]]:
        return self.select_regions(
            detections=detections,
            image=image,
            image_size=image_size,
        )