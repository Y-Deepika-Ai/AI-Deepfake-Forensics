
import json
from pathlib import Path

import torch

from .model import TemporalDeepfakeModel
from .video_preprocessing import extract_video_frames


PROJECT_DIR = Path(__file__).resolve().parent.parent

BASE_MODEL_PATH = PROJECT_DIR / "models" / "improved_model.pth"
EVAF_MODEL_PATH = PROJECT_DIR / "models" / "evaf_tc_model.pth"
THRESHOLD_PATH = PROJECT_DIR / "models" / "decision_threshold.json"

DEVICE = torch.device("cpu")


class DeepfakePredictor:

    def __init__(self):

        if not BASE_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Base checkpoint not found: {BASE_MODEL_PATH}"
            )

        if not THRESHOLD_PATH.exists():
            raise FileNotFoundError(
                f"Threshold configuration not found: {THRESHOLD_PATH}"
            )

        with open(THRESHOLD_PATH, "r", encoding="utf-8") as file:
            self.threshold_config = json.load(file)

        self.threshold = float(
            self.threshold_config["real_probability_threshold"]
        )

        self.model = TemporalDeepfakeModel().to(DEVICE)

        # Prefer a trained EVAF-TC checkpoint when one exists.
        if (
            EVAF_MODEL_PATH.exists()
            and EVAF_MODEL_PATH.stat().st_size > 1024
        ):

            checkpoint = torch.load(
                EVAF_MODEL_PATH,
                map_location=DEVICE,
                weights_only=False
            )

            state_dict = checkpoint.get(
                "model_state_dict",
                checkpoint
            )

            self.model.load_state_dict(
                state_dict,
                strict=True
            )

            self.model_source = "EVAF-TC trained checkpoint"

        else:

            checkpoint = torch.load(
                BASE_MODEL_PATH,
                map_location=DEVICE,
                weights_only=False
            )

            state_dict = checkpoint.get(
                "model_state_dict",
                checkpoint
            )

            result = self.model.load_state_dict(
                state_dict,
                strict=False
            )

            # Only the newly added EVAF-TC layers should be missing.
            allowed_missing = {
                key for key in result.missing_keys
                if key.startswith(
                    ("evaf_tc.", "feature_fusion.")
                )
            }

            unexpected_missing = (
                set(result.missing_keys) - allowed_missing
            )

            if unexpected_missing or result.unexpected_keys:
                raise RuntimeError(
                    "Checkpoint architecture mismatch. "
                    f"Missing: {unexpected_missing}; "
                    f"Unexpected: {result.unexpected_keys}"
                )

            self.model_source = (
                "Original improved checkpoint + "
                "untrained EVAF-TC branch"
            )

        self.model.eval()

    def predict(self, video_path):

        videos = extract_video_frames(
            video_path
        ).to(DEVICE)

        with torch.inference_mode():
            logits = self.model(videos)
            probabilities = torch.softmax(
                logits,
                dim=1
            )[0]

        fake_probability = float(probabilities[0].item())
        real_probability = float(probabilities[1].item())

        prediction = (
            "REAL"
            if real_probability >= self.threshold
            else "FAKE"
        )

        confidence = (
            real_probability
            if prediction == "REAL"
            else fake_probability
        )

        return {
            "prediction": prediction,
            "confidence": confidence,
            "real_probability": real_probability,
            "fake_probability": fake_probability,
            "threshold": self.threshold,
            "model": self.model_source
        }
