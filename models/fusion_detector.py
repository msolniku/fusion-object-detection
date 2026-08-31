from __future__ import annotations

import os
import json
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

try:
    from models.detr_detector import DETRDetector
    from models.yolo_detector import YOLODetector
    from models.proposal_fusion import ProposalFusion
    from models.hard_region_selector import HardRegionSelector
    from models.clip_guidance import ClipGuidance
    from models.feature_extractor import FeatureExtractor
    from models.refinement_network import RefinementNetwork
except ImportError:
    from detr_detector import DETRDetector
    from yolo_detector import YOLODetector
    from proposal_fusion import ProposalFusion
    from hard_region_selector import HardRegionSelector
    from clip_guidance import ClipGuidance
    from feature_extractor import FeatureExtractor
    from refinement_network import RefinementNetwork


class FusionDetector:
    """
    Main inference pipeline WITHOUT cropping.
    1. DETR on full image
    2. YOLO on full image (always)
    3. Fusion of DETR + YOLO
    4. CLIP guidance (optional)
    5. Refinement network
    """

    def __init__(
        self,
        detr_model_name: str = "SenseTime/deformable-detr",
        detr_weights_path: Optional[str] = None,
        yolo_model_name: str = "yolov8m.pt",
        refinement_weights: Optional[str] = None,
        device: Optional[str] = None,
        detr_confidence_threshold: float = 0.30,
        yolo_confidence_threshold: float = 0.25,
        fusion_iou_threshold: float = 0.50,
        decision_threshold: float = 0.30,
        use_clip_guidance: bool = True,
    ):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        self.detr_confidence_threshold = float(detr_confidence_threshold)
        self.yolo_confidence_threshold = float(yolo_confidence_threshold)
        self.fusion_iou_threshold = float(fusion_iou_threshold)
        self.decision_threshold = float(decision_threshold)
        self.use_clip_guidance = use_clip_guidance

        self.class_name_to_coco_id = {
            "person": 1, "bicycle": 2, "car": 3, "motorcycle": 4, "airplane": 5,
            "bus": 6, "train": 7, "truck": 8, "boat": 9, "traffic light": 10,
            "fire hydrant": 11, "stop sign": 13, "parking meter": 14, "bench": 15,
            "bird": 16, "cat": 17, "dog": 18, "horse": 19, "sheep": 20,
            "cow": 21, "elephant": 22, "bear": 23, "zebra": 24, "giraffe": 25,
            "backpack": 27, "umbrella": 28, "handbag": 31, "tie": 32, "suitcase": 33,
            "frisbee": 34, "skis": 35, "snowboard": 36, "sports ball": 37, "kite": 38,
            "baseball bat": 39, "baseball glove": 40, "skateboard": 41, "surfboard": 42,
            "tennis racket": 43, "bottle": 44, "wine glass": 46, "cup": 47, "fork": 48,
            "knife": 49, "spoon": 50, "bowl": 51, "banana": 52, "apple": 53,
            "sandwich": 54, "orange": 55, "broccoli": 56, "carrot": 57, "hot dog": 58,
            "pizza": 59, "donut": 60, "cake": 61, "chair": 62, "couch": 63,
            "potted plant": 64, "bed": 65, "dining table": 67, "toilet": 70,
            "tv": 72, "laptop": 73, "mouse": 74, "remote": 75, "keyboard": 76,
            "cell phone": 77, "microwave": 78, "oven": 79, "toaster": 80,
            "sink": 81, "refrigerator": 82, "book": 84, "clock": 85, "vase": 86,
            "scissors": 87, "teddy bear": 88, "hair drier": 89, "toothbrush": 90
        }

        print("\n🚀 Loading Fusion Detector (NO CROP) with Deformable DETR...")

        self.detr = DETRDetector(
            model_name=detr_model_name,
            weights_path=detr_weights_path,
            confidence_threshold=self.detr_confidence_threshold,
            device=self.device,
        )

        self.yolo = YOLODetector(
            model_name=yolo_model_name,
            confidence_threshold=self.yolo_confidence_threshold,
            device=self.device,
            use_coco91_mapping=True,
        )

        self.proposal_fusion = ProposalFusion(
            iou_threshold=fusion_iou_threshold,
            same_class_only=True,
            confidence_boost=0.05,
            min_confidence=0.05,
        )

        self.region_selector = HardRegionSelector(
            small_object_area_ratio=0.01,
            confidence_threshold=0.55,
        )

        self.clip_guidance = ClipGuidance(device=self.device) if use_clip_guidance else None

        self.feature_extractor = FeatureExtractor(
            clip_guidance=self.clip_guidance,
            device=self.device,
        )

        self.refinement_net = RefinementNetwork(input_dim=17).to(self.device)

        self.normalize_features = False
        self.feature_mean = None
        self.feature_std = None

        if refinement_weights and os.path.exists(refinement_weights):
            print(f"📦 Loading refinement weights: {refinement_weights}")
            state_dict = torch.load(refinement_weights, map_location=self.device)
            self.refinement_net.load_state_dict(state_dict)

            stats_path = os.path.join(os.path.dirname(refinement_weights), "refiner_stats.json")
            if os.path.exists(stats_path):
                with open(stats_path, "r") as f:
                    stats = json.load(f)
                self.normalize_features = stats.get("normalize_features", False)
                if self.normalize_features:
                    mean_list = stats.get("feature_mean")
                    std_list = stats.get("feature_std")
                    if mean_list and std_list:
                        self.feature_mean = torch.tensor(mean_list, dtype=torch.float32).to(self.device)
                        self.feature_std = torch.tensor(std_list, dtype=torch.float32).to(self.device)
                        print("✅ Loaded feature normalization stats.")
                    else:
                        print("⚠️ Normalization stats missing. Disabling.")
                        self.normalize_features = False
            else:
                print("⚠️ refiner_stats.json not found. Disabling normalization.")
        else:
            print("⚠️ Refinement weights not provided or missing. Using raw outputs.")

        self.refinement_net.eval()
        print("✅ Fusion Detector ready (NO CROP)")

    @staticmethod
    def _clamp_bbox(
        bbox: List[float],
        image_width: int,
        image_height: int,
    ) -> List[float]:
        x1, y1, x2, y2 = bbox
        x1 = max(0.0, min(float(x1), float(image_width - 1)))
        y1 = max(0.0, min(float(y1), float(image_height - 1)))
        x2 = max(0.0, min(float(x2), float(image_width)))
        y2 = max(0.0, min(float(y2), float(image_height)))
        if x2 <= x1:
            x2 = min(float(image_width), x1 + 1.0)
        if y2 <= y1:
            y2 = min(float(image_height), y1 + 1.0)
        return [x1, y1, x2, y2]

    @staticmethod
    def _bbox_area(bbox: List[float]) -> float:
        return max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))

    def _estimate_hardness(self, det: Dict[str, Any], image_width: int, image_height: int) -> float:
        bbox = det.get("bbox")
        if bbox is None:
            return 0.0
        conf = float(det.get("confidence", 0.0))
        area_ratio = self._bbox_area(bbox) / max(1.0, float(image_width * image_height))
        hardness = max(0.0, 1.0 - conf)
        if area_ratio < 0.015:
            hardness += 0.20
        if area_ratio < 0.005:
            hardness += 0.10
        return float(max(0.0, min(1.0, hardness)))

    def _attach_clip_guidance(self, image: Image.Image, detections: List[Dict[str, Any]]) -> None:
        if self.clip_guidance is None:
            for det in detections:
                det.setdefault("clip_similarity_score", 0.0)
                det.setdefault("clip_difficulty_score", 0.0)
                det.setdefault("clip_best_prompt", "")
                det.setdefault("clip_best_prompt_score", 0.0)
            return
        for det in detections:
            try:
                clip_out = self.clip_guidance.score_detection(image=image, detection=det)
                det["clip_similarity_score"] = float(clip_out.get("similarity_score", 0.0))
                det["clip_difficulty_score"] = float(clip_out.get("difficulty_score", 0.0))
                det["clip_best_prompt"] = clip_out.get("best_prompt", "")
                det["clip_best_prompt_score"] = float(clip_out.get("best_prompt_score", 0.0))
            except Exception:
                det["clip_similarity_score"] = 0.0
                det["clip_difficulty_score"] = 0.0
                det["clip_best_prompt"] = ""
                det["clip_best_prompt_score"] = 0.0

    def _refine_detections(self, image: Image.Image, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not detections:
            return []
        image_width, image_height = image.size
        for det in detections:
            det["hardness_score"] = self._estimate_hardness(
                det=det,
                image_width=image_width,
                image_height=image_height,
            )
        features_list = []
        valid_detections = []
        for det in detections:
            try:
                feat = self.feature_extractor.extract(
                    detection=det,
                    all_detections=detections,
                    image=image,
                )
                features_list.append(feat)
                valid_detections.append(det)
            except Exception:
                continue
        if not features_list:
            return []
        features_tensor = torch.stack(features_list).to(self.device)

        if self.normalize_features and self.feature_mean is not None and self.feature_std is not None:
            features_tensor = (features_tensor - self.feature_mean) / self.feature_std

        with torch.no_grad():
            refined_scores = self.refinement_net(features_tensor).detach().cpu().tolist()
        refined_detections = []
        for det, score in zip(valid_detections, refined_scores):
            out = dict(det)
            out["raw_confidence"] = float(det.get("confidence", 0.0))
            out["refinement_score"] = float(score)
            out["confidence"] = float(score)
            out["source"] = "fusion"
            refined_detections.append(out)
        return refined_detections

    def _apply_classwise_nms(self, detections: List[Dict[str, Any]], iou_threshold: float = 0.50) -> List[Dict[str, Any]]:
        if not detections:
            return []
        detections_sorted = sorted(detections, key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
        kept = []
        for det in detections_sorted:
            suppress = False
            for kept_det in kept:
                if det.get("class") != kept_det.get("class"):
                    continue
                iou = self.region_selector.calculate_iou(det["bbox"], kept_det["bbox"])
                if iou >= iou_threshold:
                    suppress = True
                    break
            if not suppress:
                kept.append(det)
        return kept

    def _ensure_class_id(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for det in detections:
            if "class_id" not in det or det["class_id"] is None or det["class_id"] == -1:
                class_name = det.get("class")
                if class_name:
                    det["class_id"] = self.class_name_to_coco_id.get(class_name, -1)
                else:
                    det["class_id"] = -1
        return detections

    def detect(self, image: Image.Image, return_intermediates: bool = False):
        if image is None:
            raise ValueError("image is None")
        image = image.convert("RGB")
        image_width, image_height = image.size

        detr_detections = self.detr.detect(
            image=image,
            confidence_threshold=self.detr_confidence_threshold
        )

        yolo_full_detections = self.yolo.detect(
            image=image,
            confidence_threshold=self.yolo_confidence_threshold
        )

        all_detections = detr_detections + yolo_full_detections

        fused_detections = self.proposal_fusion.fuse(all_detections)
        fused_detections = self._ensure_class_id(fused_detections)

        if self.clip_guidance is not None:
            self._attach_clip_guidance(image, fused_detections)

        refined_detections = self._refine_detections(image=image, detections=fused_detections)
        refined_detections = self._ensure_class_id(refined_detections)

        final_detections = [
            d for d in refined_detections
            if float(d.get("confidence", 0.0)) >= self.decision_threshold
        ]
        final_detections = self._apply_classwise_nms(final_detections, iou_threshold=0.50)
        final_detections.sort(key=lambda d: float(d.get("confidence", 0.0)), reverse=True)
        final_detections = self._ensure_class_id(final_detections)

        if return_intermediates:
            return {
                "detr_detections": detr_detections,
                "yolo_full_detections": yolo_full_detections,
                "fused_detections": fused_detections,
                "refined_detections": refined_detections,
                "final_detections": final_detections,
            }
        return final_detections