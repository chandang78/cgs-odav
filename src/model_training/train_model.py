"""
Train YOLOv8n on the prepared BDD subset.
"""

import argparse
import logging
from pathlib import Path
from ultralytics import YOLO

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train YOLOv8n on BDD subset.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of training epochs (default: 1).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=4,
        help="Batch size for training (default: 4).",
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for YOLO training."""
    args = parse_args()

    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")
    if args.batch < 1:
        raise ValueError(f"--batch must be >= 1, got {args.batch}")

    project_root = Path(__file__).resolve().parents[2]
    data_config = project_root / "configs" / "bdd_subset.yaml"
    if not data_config.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_config}")

    logger.info("Initializing YOLO model: yolov8n.pt")
    model = YOLO("yolov8n.pt")

    logger.info(
        "Starting training with epochs=%d, batch=%d, data=%s",
        args.epochs,
        args.batch,
        data_config,
    )
    model.train(
        data=str(data_config),
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        device="cpu",
        project="experiments/exp1",
        name="yolov8_bdd_subset",
        exist_ok=True,
    )
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
