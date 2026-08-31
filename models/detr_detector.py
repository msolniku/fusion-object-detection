import os
import torch
from PIL import Image
from transformers import DetrImageProcessor, AutoModelForObjectDetection


class DETRDetector:
    """
    Unified detector for DETR and Deformable DETR using DetrImageProcessor
    """

    def __init__(
        self,
        model_name: str = "SenseTime/deformable-detr",
        weights_path: str = None,
        confidence_threshold: float = 0.30,
        device: str = None,
        use_local_files_only: bool = False,
    ):
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.confidence_threshold = float(confidence_threshold)

        print(f"\n🚀 Loading Deformable DETR ('{model_name}') on {self.device} with threshold={self.confidence_threshold}")

        try:
            self.processor = DetrImageProcessor.from_pretrained(
                model_name,
                local_files_only=use_local_files_only
            )
        except Exception as e:
            print(f"⚠️ Failed to load processor with DetrImageProcessor: {e}")
            print("🔄 Trying AutoImageProcessor as fallback...")
            from transformers import AutoImageProcessor
            self.processor = AutoImageProcessor.from_pretrained(
                model_name,
                local_files_only=use_local_files_only
            )

        try:
            self.model = AutoModelForObjectDetection.from_pretrained(
                model_name,
                local_files_only=use_local_files_only
            )
        except Exception as e:
            print(f"❌ Failed to load model: {e}")
            raise

        if weights_path is not None:
            if not os.path.exists(weights_path):
                raise FileNotFoundError(f"Weight file not found: {weights_path}")
            print(f"📦 Loading custom weights: {weights_path}")
            checkpoint = torch.load(weights_path, map_location="cpu")
            if isinstance(checkpoint, dict):
                if "model" in checkpoint:
                    checkpoint = checkpoint["model"]
                elif "state_dict" in checkpoint:
                    checkpoint = checkpoint["state_dict"]
            clean_state = {}
            for k, v in checkpoint.items():
                if k.startswith("module."):
                    k = k.replace("module.", "")
                clean_state[k] = v
            missing, unexpected = self.model.load_state_dict(clean_state, strict=False)
            print(f"Missing keys: {len(missing)}")
            print(f"Unexpected keys: {len(unexpected)}")

        self.model.to(self.device)
        self.model.eval()
        print("✅ Deformable DETR ready")
        print("Classes:", len(self.model.config.id2label))

    def detect(self, image, confidence_threshold=None):
        if not isinstance(image, Image.Image):
            raise TypeError("Input must be PIL.Image")

        threshold = float(confidence_threshold) if confidence_threshold is not None else self.confidence_threshold

        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([[image.height, image.width]], device=self.device)
        detections = self.processor.post_process_object_detection(
            outputs,
            threshold=threshold,
            target_sizes=target_sizes,
        )[0]

        results = []
        for box, score, label in zip(
            detections["boxes"],
            detections["scores"],
            detections["labels"],
        ):
            class_id = int(label)
            if class_id not in self.model.config.id2label:
                continue
            class_name = self.model.config.id2label[class_id]
            x1, y1, x2, y2 = box.tolist()
            results.append({
                "class": class_name,
                "confidence": float(score.item()),
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "class_id": class_id,
                "source": "detr",
                "is_noise": False,
            })
        return results