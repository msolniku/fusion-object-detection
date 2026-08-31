from __future__ import annotations

from typing import List, Dict, Any, Optional
import math


class ProposalFusion:
    """
    Fuse DETR and YOLO proposals.

    FIXES APPLIED:
    1. Only allows fusion between DIFFERENT sources (DETR + YOLO).
       No more DETR+DETR or YOLO+YOLO fusion (eliminates chain merging and 30+ sources bug).
    2. If YOLO exists in the group, fused confidence = MAX(confidences) instead of weighted average.
    3. If YOLO exists in the group, class label is taken from the best YOLO detection.
    4. Weighted Box Fusion (WBF) is applied only for the bounding boxes of different sources.
    """

    def __init__(
        self,
        iou_threshold: float = 0.4,
        same_class_only: bool = True,
        confidence_boost: float = 0.05,
        min_confidence: float = 0.05,
    ):
        self.iou_threshold = iou_threshold
        self.same_class_only = same_class_only
        self.confidence_boost = confidence_boost
        self.min_confidence = min_confidence

    @staticmethod
    def calculate_iou(box_a, box_b) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        inter_w = max(0.0, x2 - x1)
        inter_h = max(0.0, y2 - y1)
        intersection = inter_w * inter_h

        area_a = max(0.0, (box_a[2] - box_a[0])) * max(0.0, (box_a[3] - box_a[1]))
        area_b = max(0.0, (box_b[2] - box_b[0])) * max(0.0, (box_b[3] - box_b[1]))

        union = area_a + area_b - intersection
        if union <= 0:
            return 0.0
        return intersection / union

    @staticmethod
    def _weighted_box_average(detections: List[Dict[str, Any]]) -> List[float]:
        """
        Weighted Box Fusion (WBF) core: averages boxes using confidence as weight.
        """
        weights = []
        boxes = []
        for d in detections:
            conf = float(d.get("confidence", 0.0))
            weights.append(max(conf, 1e-6))
            boxes.append(d["bbox"])

        wsum = sum(weights)
        if wsum <= 0:
            return detections[0]["bbox"][:]

        fused = []
        for coord_idx in range(4):
            coord = sum(boxes[i][coord_idx] * weights[i] for i in range(len(detections))) / wsum
            fused.append(float(coord))
        return fused

    @staticmethod
    def _fused_confidence(detections: List[Dict[str, Any]], boost: float = 0.05) -> float:
        """
        Fallback weighted confidence (used only if no YOLO is present, which shouldn't happen for fusion).
        """
        weights = []
        confs = []
        for d in detections:
            conf = float(d.get("confidence", 0.0))
            weights.append(max(conf, 1e-6))
            confs.append(conf)

        wsum = sum(weights)
        if wsum <= 0:
            return 0.0

        weighted_conf = sum(confs[i] * weights[i] for i in range(len(detections))) / wsum
        agreement_bonus = boost * max(0, len(detections) - 1)
        return float(min(1.0, weighted_conf + agreement_bonus))

    def fuse(
        self,
        detections: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not detections:
            return []

        filtered_detections = [d for d in detections if float(d.get("confidence", 0.0)) >= self.min_confidence]
        if not filtered_detections:
            return []

        # Sort by confidence descending
        detections_sorted = sorted(
            filtered_detections,
            key=lambda d: float(d.get("confidence", 0.0)),
            reverse=True,
        )

        n = len(detections_sorted)
        used = [False] * n
        fused_results = []

        for i in range(n):
            if used[i]:
                continue

            # Start a new group with the highest confidence unused detection
            group_indices = [i]
            used[i] = True
            sources_in_group = {detections_sorted[i].get("source", "unknown")}
            ref_bbox = detections_sorted[i]["bbox"]

            for j in range(i + 1, n):
                if used[j]:
                    continue

                # 1. IoU check against the reference box (prevents chain merging)
                if self.calculate_iou(ref_bbox, detections_sorted[j]["bbox"]) < self.iou_threshold:
                    continue

                # 2. Same class check (if required)
                if self.same_class_only and detections_sorted[i].get("class") != detections_sorted[j].get("class"):
                    continue

                src_j = detections_sorted[j].get("source", "unknown")

                # 3. CRITICAL FIX: DO NOT allow duplicate sources in the same group.
                # This prevents DETR+DETR and YOLO+YOLO fusion, eliminating the 30-source bug.
                if src_j in sources_in_group:
                    continue

                # If we reach here, it's a valid DETR+YOLO (or YOLO+DETR) pair.
                group_indices.append(j)
                used[j] = True
                sources_in_group.add(src_j)

            # ==========================================================
            # Process the group
            # ==========================================================
            if len(group_indices) == 1:
                # No fusion: keep the detection as is (single source)
                only_det = detections_sorted[i]
                fused_results.append(
                    {
                        "class": only_det.get("class", "unknown"),
                        "class_id": only_det.get("class_id", -1),
                        "confidence": float(only_det.get("confidence", 0.0)),
                        "bbox": [float(x) for x in only_det["bbox"]],
                        "source": only_det.get("source", "unknown"),  # Keep original source name
                        "is_noise": bool(only_det.get("is_noise", False)),
                        "fused_from": [only_det.get("source", "unknown")],
                        "num_sources": 1,
                    }
                )
                continue

            # ==========================================================
            # Fusion case (only happens when we have DETR + YOLO)
            # ==========================================================
            group_dets = [detections_sorted[idx] for idx in group_indices]

            # Check if YOLO is among the sources
            has_yolo = any(d.get("source") == "yolo" for d in group_dets)

            # 1. Bounding Box: Weighted Box Fusion (WBF) using confidences
            fused_box = self._weighted_box_average(group_dets)

            # 2. Fused Confidence: 
            #    - If YOLO exists -> MAX (prevents YOLO's high score from being diluted)
            #    - Else -> Weighted average (fallback, though practically never happens here)
            if has_yolo:
                fused_conf = max(float(d.get("confidence", 0.0)) for d in group_dets)
            else:
                fused_conf = self._fused_confidence(group_dets, boost=self.confidence_boost)

            # 3. Fused Class:
            #    - If YOLO exists -> Use class from the YOLO detection with highest confidence
            #    - Else -> Use class from the best detection (DETR)
            if has_yolo:
                yolo_candidates = [d for d in group_dets if d.get("source") == "yolo"]
                best_yolo = max(yolo_candidates, key=lambda x: float(x.get("confidence", 0.0)))
                fused_class = best_yolo.get("class", "unknown")
                class_id = best_yolo.get("class_id", -1)
            else:
                best_det = max(group_dets, key=lambda d: float(d.get("confidence", 0.0)))
                fused_class = best_det.get("class", "unknown")
                class_id = best_det.get("class_id", -1)

            fused_from_sources = [d.get("source", "unknown") for d in group_dets]

            fused_results.append(
                {
                    "class": fused_class,
                    "class_id": class_id,
                    "confidence": fused_conf,
                    "bbox": fused_box,
                    "source": "fusion",  # Mark as fused
                    "is_noise": any(bool(d.get("is_noise", False)) for d in group_dets),
                    "fused_from": fused_from_sources,
                    "num_sources": len(sources_in_group),  # Will always be 2 now
                }
            )

        # Sort final results by confidence descending
        fused_results.sort(key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
        return fused_results