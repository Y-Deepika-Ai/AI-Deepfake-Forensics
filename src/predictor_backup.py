import json
from pathlib import Path

import torch

from .model import TemporalDeepfakeModel
from .video_preprocessing import extract_video_frames


PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "improved_model.pth"
THRESHOLD_PATH = PROJECT_DIR / "models" / "decision_threshold.json"

DEVICE = torch.device("cpu")


class DeepfakePredictor:

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}"
            )

        if not THRESHOLD_PATH.exists():
            raise FileNotFoundError(
                f"Threshold file not found: {THRESHOLD_PATH}"
            )

        with open(THRESHOLD_PATH, "r", encoding="utf-8") as f:
            self.threshold_config = json.load(f)

        self.threshold = float(
            self.threshold_config["real_probability_threshold"]
        )

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=False
        )

        self.model = TemporalDeepfakeModel().to(DEVICE)

        self.model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        self.model.eval()

    def predict(self, video_path):

        videos = extract_video_frames(video_path).to(DEVICE)

        with torch.no_grad():
            logits = self.model(videos)
            probabilities = torch.softmax(logits, dim=1)[0]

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
            "threshold": self.threshold
        }
