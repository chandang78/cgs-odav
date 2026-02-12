"""
Evaluate trained YOLOv8 model on the BDD subset.

Performs:
1) Quantitative evaluation
2) Qualitative evaluation
"""

import argparse
import logging
import statistics
from pathlib import Path
from ultralytics import YOLO

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run quantitative and qualitative YOLO evaluation."
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/detect/experiments/exp1/yolov8_bdd_subset/weights/best.pt",
        help="Path to trained weights relative to project root.",
    )
    parser.add_argument(
        "--data-config",
        type=str,
        default="configs/bdd_subset.yaml",
        help="Path to dataset config YAML relative to project root.",
    )
    parser.add_argument(
        "--val-images",
        type=str,
        default="data/bdd_yolo_subset/images/val",
        help="Path to validation images relative to project root.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help='Device for evaluation/prediction (for example: "cpu", "0").',
    )
    return parser.parse_args()


def resolve_weights_path(project_root: Path, weights_arg: str) -> Path:
    """Resolve weights path, supporting common Ultralytics output layouts."""
    direct_candidate = project_root / weights_arg
    if direct_candidate.exists():
        return direct_candidate

    fallback_candidate = project_root / "runs" / "detect" / weights_arg
    if fallback_candidate.exists():
        return fallback_candidate

    # Helpful fallback for old default in case user passes experiments/... explicitly.
    if weights_arg.startswith("experiments/"):
        detect_prefixed = project_root / "runs" / "detect" / weights_arg
        if detect_prefixed.exists():
            return detect_prefixed

    raise FileNotFoundError(
        "Trained weights not found. Checked:\n"
        f"- {direct_candidate}\n"
        f"- {fallback_candidate}\n"
        "Train the model first using src/model_training/train_model.py "
        "or provide --weights with the correct relative path."
    )


def _metric_value(metric_obj: object, attr_name: str) -> float | None:
    """Safely read a scalar metric attribute (supports attr or attr())."""
    value = getattr(metric_obj, attr_name, None)
    if value is None:
        return None
    if callable(value):
        try:
            value = value()
        except TypeError:
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def log_quantitative_metrics(
    metrics: object, class_names: dict[int, str] | None = None
) -> None:
    """Log concise quantitative metrics from Ultralytics DetMetrics."""
    box_metrics = getattr(metrics, "box", None)
    if box_metrics is None:
        logger.warning("Could not find box metrics in validation results.")
        return

    summary_fields = [
        ("mAP50-95", "map"),
        ("mAP50", "map50"),
        ("Precision", "mp"),
        ("Recall", "mr"),
        ("Fitness", "fitness"),
    ]

    logger.info("Validation complete. Quantitative summary:")
    for label, attr in summary_fields:
        value = _metric_value(box_metrics, attr)
        if value is None:
            logger.info("  %s: n/a", label)
        else:
            logger.info("  %s: %.4f", label, value)

    per_class_ap = getattr(box_metrics, "maps", None)
    if per_class_ap is None:
        return

    try:
        # maps is typically a numpy array-like with AP@0.5:0.95 per class.
        per_class_list = [float(x) for x in per_class_ap]
    except TypeError:
        return

    if not per_class_list:
        return

    logger.info("Per-class AP50-95:")
    for idx, ap in enumerate(per_class_list):
        class_label = f"class_{idx}"
        if class_names and idx in class_names:
            class_label = class_names[idx]
        logger.info("  %s: %.4f", class_label, ap)


def log_inference_runtime_summary(prediction_results: list[object]) -> None:
    """Log min/max/median inference runtime from prediction results."""
    inference_times_ms: list[float] = []
    for result in prediction_results:
        speed = getattr(result, "speed", None)
        if not isinstance(speed, dict):
            continue

        inference_time = speed.get("inference")
        try:
            inference_time_float = float(inference_time)
        except (TypeError, ValueError):
            continue

        if inference_time_float >= 0.0:
            inference_times_ms.append(inference_time_float)

    if not inference_times_ms:
        logger.warning(
            "Could not extract per-image inference times from prediction output."
        )
        return

    logger.info("Inference runtime on val dataset (ms/image):")
    logger.info("  min: %.2f", min(inference_times_ms))
    logger.info("  max: %.2f", max(inference_times_ms))
    logger.info("  median: %.2f", statistics.median(inference_times_ms))


def main() -> None:
    """Entry point for model evaluation."""
    args = parse_args()
    project_root = Path(__file__).resolve().parents[2]

    weights_path = resolve_weights_path(project_root, args.weights)
    data_config_path = project_root / args.data_config
    val_images_path = project_root / args.val_images

    if not data_config_path.exists():
        raise FileNotFoundError(f"Dataset config not found: {data_config_path}")
    if not val_images_path.exists():
        raise FileNotFoundError(f"Validation images path not found: {val_images_path}")

    logger.info("Loading trained model from: %s", weights_path)
    model = YOLO(str(weights_path))

    logger.info("Running quantitative evaluation (val)...")
    metrics = model.val(
        data=str(data_config_path),
        device=args.device,
        project="outputs/eval",
        name="bdd_subset_eval",
        exist_ok=True,
        verbose=False,
    )
    names = getattr(model, "names", None)
    if not isinstance(names, dict):
        names = None
    log_quantitative_metrics(metrics, class_names=names)

    logger.info("Running qualitative evaluation (predict on validation images)...")
    prediction_results = model.predict(
        source=str(val_images_path),
        device=args.device,
        save=True,
        project="outputs/predictions",
        name="bdd_subset_predictions",
        exist_ok=True,
        verbose=False,
    )
    log_inference_runtime_summary(prediction_results)
    logger.info(
        "Prediction artifacts saved under outputs/predictions/bdd_subset_predictions"
    )


if __name__ == "__main__":
    main()
