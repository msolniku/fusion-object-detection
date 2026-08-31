from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple, Union

import torch
from PIL import Image
import clip


class ClipGuidance:
    """
    CLIP-based semantic guidance module.

    This module is NOT a detector.
    It only provides:
    - semantic similarity scores
    - difficulty / hardness scores
    - optional class-conditioned guidance

    Typical use:
        score = clip_guidance.score_region(image, bbox, class_name="car")
    """

    def __init__(
        self,
        model_name: str = "ViT-B/32",
        device: Optional[str] = None,
    ):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"🚀 Loading CLIP guidance model '{model_name}' on {self.device}...")

        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()

        # Generic prompt bank for "difficulty / hardness" estimation
        self.generic_prompts = [
            "a clear object",
            "a visible object",
            "a small object",
            "a tiny object",
            "a distant object",
            "an occluded object",
            "a crowded scene",
            "a cluttered scene",
            "an object with cluttered background",
            "a blurry object",
            "a centered object",
            "a local detail",
        ]

        # Prompts that usually indicate harder regions
        self.hard_prompts = [
            "a small object",
            "a tiny object",
            "a distant object",
            "an occluded object",
            "a crowded scene",
            "a cluttered scene",
            "an object with cluttered background",
            "a blurry object",
            "a local detail",
        ]

        # Prompts that usually indicate easier / clearer regions
        self.easy_prompts = [
            "a clear object",
            "a visible object",
            "a centered object",
            "a large object",
            "a clean background object",
        ]

        self._text_cache: Dict[str, torch.Tensor] = {}
        print("✅ CLIP guidance ready")

    # ==========================================================
    # INTERNAL UTILS
    # ==========================================================
    def _normalize_features(self, x: torch.Tensor) -> torch.Tensor:
        return x / x.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    def _encode_texts(self, texts: List[str]) -> torch.Tensor:
        cache_key = "||".join(texts)

        if cache_key in self._text_cache:
            return self._text_cache[cache_key]

        text_tokens = clip.tokenize(texts).to(self.device)

        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features = self._normalize_features(text_features)

        self._text_cache[cache_key] = text_features
        return text_features

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            image_features = self._normalize_features(image_features)

        return image_features

    @staticmethod
    def _clamp_bbox(
        bbox: List[float],
        image_width: int,
        image_height: int,
    ) -> List[int]:
        x1, y1, x2, y2 = bbox

        x1 = max(0, min(int(round(x1)), image_width - 1))
        y1 = max(0, min(int(round(y1)), image_height - 1))
        x2 = max(x1 + 1, min(int(round(x2)), image_width))
        y2 = max(y1 + 1, min(int(round(y2)), image_height))

        return [x1, y1, x2, y2]

    def _crop_region(
        self,
        image: Image.Image,
        bbox: Optional[List[float]] = None,
    ) -> Image.Image:
        if bbox is None:
            return image

        w, h = image.size
        x1, y1, x2, y2 = self._clamp_bbox(bbox, w, h)

        if x2 <= x1 or y2 <= y1:
            return image

        return image.crop((x1, y1, x2, y2))

    # ==========================================================
    # PROMPTS
    # ==========================================================
    def build_class_prompts(self, class_name: str) -> List[str]:
        """
        Build class-conditioned prompts.
        """
        class_name = class_name.strip()

        return [
            f"a photo of a {class_name}",
            f"a small {class_name}",
            f"a blurry {class_name}",
            f"an occluded {class_name}",
            f"a clear {class_name}",
            f"a crowded {class_name}",
            f"a {class_name} in a cluttered scene",
        ]

    def build_extra_prompts(self, extra_prompts: Optional[List[str]]) -> List[str]:
        if not extra_prompts:
            return []
        clean = []
        for p in extra_prompts:
            if isinstance(p, str) and p.strip():
                clean.append(p.strip())
        return clean

    # ==========================================================
    # SCORING
    # ==========================================================
    def score_region(
        self,
        image: Image.Image,
        bbox: Optional[List[float]] = None,
        class_name: Optional[str] = None,
        extra_prompts: Optional[List[str]] = None,
    ) -> Dict[str, object]:
        """
        Score a region using CLIP.

        Returns a dict with:
        - similarity_score: float in [0,1]
        - difficulty_score: float in [0,1]  (higher = harder)
        - best_prompt: str
        - prompt_scores: dict[str, float]
        - class_name: str | None
        """

        region = self._crop_region(image, bbox=bbox)

        image_features = self._encode_image(region)

        prompt_list: List[str] = []

        # 1) generic hardness prompts
        prompt_list.extend(self.generic_prompts)

        # 2) class-specific prompts if provided
        class_prompts: List[str] = []
        if class_name is not None and class_name.strip():
            class_prompts = self.build_class_prompts(class_name)
            prompt_list.extend(class_prompts)

        # 3) extra prompts if provided
        extra_prompt_list = self.build_extra_prompts(extra_prompts)
        prompt_list.extend(extra_prompt_list)

        # remove duplicates while preserving order
        seen = set()
        unique_prompts = []
        for p in prompt_list:
            if p not in seen:
                seen.add(p)
                unique_prompts.append(p)

        text_features = self._encode_texts(unique_prompts)

        with torch.no_grad():
            similarities = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            scores = similarities.squeeze(0).detach().cpu().tolist()

        prompt_scores = {
            unique_prompts[i]: float(scores[i])
            for i in range(len(unique_prompts))
        }

        best_prompt = max(prompt_scores.items(), key=lambda kv: kv[1])[0]
        best_score = float(prompt_scores[best_prompt])

        # Difficulty score:
        # - if class is known, use class prompts + hardness prompts
        # - otherwise, use hardness prompts only
        hard_score = 0.0
        easy_score = 0.0

        for p in self.hard_prompts:
            if p in prompt_scores:
                hard_score += prompt_scores[p]

        for p in self.easy_prompts:
            if p in prompt_scores:
                easy_score += prompt_scores[p]

        # normalize by counts
        hard_score = hard_score / max(1, len([p for p in self.hard_prompts if p in prompt_scores]))
        easy_score = easy_score / max(1, len([p for p in self.easy_prompts if p in prompt_scores]))

        # primary difficulty estimate
        # higher hard_score and lower easy_score => harder region
        difficulty_score = 0.5 * hard_score + 0.5 * (1.0 - easy_score)

        # if class prompts exist, use them to refine similarity
        class_similarity = None
        if class_prompts:
            class_scores = [prompt_scores[p] for p in class_prompts if p in prompt_scores]
            if class_scores:
                class_similarity = max(class_scores)

        similarity_score = class_similarity if class_similarity is not None else best_score

        return {
            "class_name": class_name,
            "bbox": bbox,
            "similarity_score": float(similarity_score),
            "difficulty_score": float(max(0.0, min(1.0, difficulty_score))),
            "best_prompt": best_prompt,
            "best_prompt_score": float(best_score),
            "prompt_scores": prompt_scores,
            "region_size": region.size,
        }

    def score_detection(
        self,
        image: Image.Image,
        detection: Dict[str, object],
        extra_prompts: Optional[List[str]] = None,
    ) -> Dict[str, object]:
        """
        Convenience wrapper for a detection dict.
        """
        bbox = detection.get("bbox", None)
        class_name = detection.get("class", None)

        return self.score_region(
            image=image,
            bbox=bbox,
            class_name=class_name if isinstance(class_name, str) else None,
            extra_prompts=extra_prompts,
        )

    def get_text_embedding(
        self,
        prompt: Union[str, List[str]],
    ) -> torch.Tensor:
        """
        Return normalized text embedding(s) for external use.
        """
        if isinstance(prompt, str):
            texts = [prompt]
        else:
            texts = list(prompt)

        return self._encode_texts(texts)

    # backward-compatible aliases
    def get_guidance_score(
        self,
        image: Image.Image,
        bbox: Optional[List[float]] = None,
        class_name: Optional[str] = None,
        extra_prompts: Optional[List[str]] = None,
    ) -> Dict[str, object]:
        return self.score_region(
            image=image,
            bbox=bbox,
            class_name=class_name,
            extra_prompts=extra_prompts,
        )

    def get_similarity_score(
        self,
        image: Image.Image,
        bbox: Optional[List[float]] = None,
        class_name: Optional[str] = None,
    ) -> float:
        out = self.score_region(image=image, bbox=bbox, class_name=class_name)
        return float(out["similarity_score"])


# ==========================================================
# QUICK TEST (image path updated)
# ==========================================================
if __name__ == "__main__":
    # New path aligned with the paper project
    image_path = r"C:\learning\paper\code\models\test.jpg"   # <--- path changed

    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        raise SystemExit(1)

    image = Image.open(image_path).convert("RGB")

    clip_guidance = ClipGuidance()

    bbox = [50, 50, 250, 250]
    result = clip_guidance.score_region(
        image=image,
        bbox=bbox,
        class_name="car",
    )

    print("\nCLIP Guidance Result:")
    print("=" * 60)
    for k, v in result.items():
        if k == "prompt_scores":
            print(f"{k}:")
            for pk, pv in list(v.items())[:8]:
                print(f"  {pk}: {pv:.4f}")
        else:
            print(f"{k}: {v}")