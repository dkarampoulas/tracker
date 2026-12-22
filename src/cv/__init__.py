"""Computer vision and pitch homography package for Premier League Match Tracker."""

from src.cv.accelerator import (
    HardwareProfile,
    export_yolo_to_onnx,
    probe_hardware,
    register_torch_cuda_dlls,
    run_hardware_benchmark,
)
from src.cv.detector_tracker import FootballDetectorTracker, KalmanBallTracker
from src.cv.homography import PitchHomographyEstimator
from src.cv.reid_ocr import (
    JerseyDigitNet,
    JerseyNumberOCR,
    JerseyVoteAccumulator,
    MultiStripeAppearanceEmbedder,
    PlayerReIDAndOCRManager,
    train_or_load_jersey_ocr_model,
)
from src.cv.team_classifier import JerseyTeamClassifier

__all__ = [
    "FootballDetectorTracker",
    "HardwareProfile",
    "JerseyDigitNet",
    "JerseyNumberOCR",
    "JerseyTeamClassifier",
    "JerseyVoteAccumulator",
    "KalmanBallTracker",
    "MultiStripeAppearanceEmbedder",
    "PitchHomographyEstimator",
    "PlayerReIDAndOCRManager",
    "export_yolo_to_onnx",
    "probe_hardware",
    "register_torch_cuda_dlls",
    "run_hardware_benchmark",
    "train_or_load_jersey_ocr_model",
]
