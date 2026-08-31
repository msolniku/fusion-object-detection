import torch
from ultralytics import YOLO
from ultralytics.data.converter import coco80_to_coco91_class


class YOLODetector:
    def __init__(self, model_name="yolov8l.pt", confidence_threshold=0.30, device=None, use_coco91_mapping=True):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.confidence_threshold = confidence_threshold
        self.use_coco91_mapping = use_coco91_mapping

        print(f"🚀 Loading YOLO '{model_name}' on {self.device}...")

        self.model = YOLO(model_name)

        try:
            self.model.to(self.device)
        except Exception:
            pass

        if self.use_coco91_mapping:
            self.mapping = coco80_to_coco91_class()
        else:
            self.mapping = None

        print("✅ YOLO ready")

    def detect(self, image, confidence_threshold=None):
        threshold = self.confidence_threshold if confidence_threshold is None else confidence_threshold

        results = self.model.predict(source=image, conf=threshold, verbose=False)

        detections = []

        for r in results:
            boxes = r.boxes

            if boxes is None:
                continue

            for i in range(len(boxes)):
                conf = float(boxes.conf[i])
                if conf < threshold:
                    continue

                cls_id = int(boxes.cls[i])
                cls_name = self.model.names.get(cls_id, str(cls_id))
                bbox = boxes.xyxy[i].tolist()

                if self.use_coco91_mapping and self.mapping is not None:
                    coco_id = self.mapping[cls_id]
                    if coco_id == 0:
                        pass
                    category_id = coco_id
                else:
                    category_id = cls_id

                detections.append(
                    {
                        "class_id": category_id,
                        "class": cls_name,
                        "confidence": conf,
                        "bbox": bbox,
                        "source": "yolo",
                        "is_noise": False,
                        "yolo_class_id": cls_id,
                    }
                )

        return detections