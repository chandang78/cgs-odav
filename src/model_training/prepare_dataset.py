"""
Prepare a YOLO-formatted subset from BDD100K train/val data.

This script:
1. Randomly samples images from train/val splits.
2. Copies sampled images into the subset directory.
3. Converts BDD box annotations to YOLO text files.
4. Creates empty label files for images with no detections.
"""

import argparse
import json
import logging
import random
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

CLASS_TO_ID: Dict[str, int] = {
    "car": 0,
    "bus": 1,
    "train": 2,
    "person": 3,
    "rider": 4,
    "traffic light": 5,
    "traffic sign": 6,
    "truck": 7,
    "bike": 8,
    "motor": 9,
}

IMAGE_WIDTH = 1280.0
IMAGE_HEIGHT = 720.0
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Create a BDD100K YOLO subset for transfer learning."
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=100,
        help="Number of train images to include in the subset (default: 100).",
    )
    parser.add_argument(
        "--val-size",
        type=int,
        default=20,
        help="Number of val images to include in the subset (default: 20).",
    )
    return parser.parse_args()


def _to_float(value: object) -> Optional[float]:
    """Safely convert values to float."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def convert_bbox_to_yolo(
    box2d: Dict[str, object], image_width: float, image_height: float
) -> Optional[Tuple[float, float, float, float]]:
    """
    Convert BDD box2d format to normalized YOLO bbox format.

    BDD: x1, y1, x2, y2 (absolute pixels)
    YOLO: x_center, y_center, width, height (normalized 0..1)
    """
    x1 = _to_float(box2d.get("x1"))
    y1 = _to_float(box2d.get("y1"))
    x2 = _to_float(box2d.get("x2"))
    y2 = _to_float(box2d.get("y2"))

    if x1 is None or y1 is None or x2 is None or y2 is None:
        return None

    x_min, x_max = sorted((x1, x2))
    y_min, y_max = sorted((y1, y2))

    # Clamp to image bounds to avoid invalid normalized values.
    x_min = max(0.0, min(x_min, image_width))
    x_max = max(0.0, min(x_max, image_width))
    y_min = max(0.0, min(y_min, image_height))
    y_max = max(0.0, min(y_max, image_height))

    bbox_width = x_max - x_min
    bbox_height = y_max - y_min
    if bbox_width <= 0.0 or bbox_height <= 0.0:
        return None

    x_center = ((x_min + x_max) / 2.0) / image_width
    y_center = ((y_min + y_max) / 2.0) / image_height
    norm_width = bbox_width / image_width
    norm_height = bbox_height / image_height

    x_center = max(0.0, min(x_center, 1.0))
    y_center = max(0.0, min(y_center, 1.0))
    norm_width = max(0.0, min(norm_width, 1.0))
    norm_height = max(0.0, min(norm_height, 1.0))

    return x_center, y_center, norm_width, norm_height


def load_yolo_annotations(annotation_path: Path) -> Dict[str, List[str]]:
    """
    Parse a BDD annotation file into per-image YOLO label lines.

    Returns:
        Dictionary mapping image filename (e.g., "abc.jpg") to YOLO label lines.
    """
    if not annotation_path.exists():
        raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

    with annotation_path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if not isinstance(payload, list):
        raise ValueError(f"Expected list JSON in {annotation_path}")

    image_to_lines: Dict[str, List[str]] = {}
    for image_entry in payload:
        if not isinstance(image_entry, dict):
            continue

        image_name = image_entry.get("name")
        if not isinstance(image_name, str) or not image_name.strip():
            continue

        labels = image_entry.get("labels", [])
        yolo_lines: List[str] = []
        if isinstance(labels, list):
            for label in labels:
                if not isinstance(label, dict):
                    continue

                category = label.get("category")
                if category not in CLASS_TO_ID:
                    continue

                box2d = label.get("box2d")
                if not isinstance(box2d, dict):
                    # Skip non-detection entries (e.g., segmentation/poly2d only).
                    continue

                converted = convert_bbox_to_yolo(box2d, IMAGE_WIDTH, IMAGE_HEIGHT)
                if converted is None:
                    continue

                x_center, y_center, width, height = converted
                class_id = CLASS_TO_ID[category]
                yolo_lines.append(
                    f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                )

        image_to_lines[image_name] = yolo_lines

    return image_to_lines


def get_split_images(split_dir: Path) -> List[Path]:
    """Return all image files from a split directory."""
    if not split_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {split_dir}")
    if not split_dir.is_dir():
        raise ValueError(f"Expected directory for images split: {split_dir}")

    image_paths = [
        path
        for path in split_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(image_paths)


def select_subset(images: List[Path], subset_size: int, split_name: str) -> List[Path]:
    """Randomly sample subset images from a split."""
    if subset_size < 0:
        raise ValueError(f"{split_name} subset size must be >= 0, got {subset_size}")

    available = len(images)
    if subset_size > available:
        logger.warning(
            "%s subset size (%d) is greater than available images (%d). "
            "Using all available images.",
            split_name,
            subset_size,
            available,
        )
        subset_size = available

    return random.sample(images, subset_size)


def write_label_file(label_path: Path, lines: List[str]) -> None:
    """Write YOLO label lines to file. Empty list creates empty file."""
    content = "\n".join(lines)
    if content:
        content += "\n"
    label_path.write_text(content, encoding="utf-8")


def process_split(
    split_name: str,
    subset_size: int,
    source_images_root: Path,
    subset_root: Path,
    image_to_lines: Dict[str, List[str]],
) -> Tuple[int, int]:
    """
    Process one split by sampling images and writing subset outputs.

    Returns:
        (number_of_images_written, number_of_total_objects_written)
    """
    source_split_dir = source_images_root / split_name
    target_images_dir = subset_root / "images" / split_name
    target_labels_dir = subset_root / "labels" / split_name
    target_images_dir.mkdir(parents=True, exist_ok=True)
    target_labels_dir.mkdir(parents=True, exist_ok=True)

    available_images = get_split_images(source_split_dir)
    selected_images = select_subset(available_images, subset_size, split_name)

    objects_written = 0
    for image_path in selected_images:
        target_image_path = target_images_dir / image_path.name
        shutil.copy2(image_path, target_image_path)

        label_lines = image_to_lines.get(image_path.name, [])
        objects_written += len(label_lines)

        label_path = target_labels_dir / f"{image_path.stem}.txt"
        write_label_file(label_path, label_lines)

    logger.info(
        "Prepared %s subset: %d images, %d objects",
        split_name,
        len(selected_images),
        objects_written,
    )
    return len(selected_images), objects_written


def main() -> None:
    """Entry point."""
    args = parse_args()

    project_root = Path(__file__).resolve().parents[2]
    raw_images_root = project_root / "data" / "raw" / "images"
    raw_labels_root = project_root / "data" / "raw" / "labels"
    subset_root = project_root / "data" / "bdd_yolo_subset"

    train_annotation_path = raw_labels_root / "bdd100k_labels_images_train.json"
    val_annotation_path = raw_labels_root / "bdd100k_labels_images_val.json"

    logger.info("Loading train annotations: %s", train_annotation_path)
    train_annotations = load_yolo_annotations(train_annotation_path)
    logger.info("Loading val annotations: %s", val_annotation_path)
    val_annotations = load_yolo_annotations(val_annotation_path)
    print()

    train_count, train_objects = process_split(
        split_name="train",
        subset_size=args.train_size,
        source_images_root=raw_images_root,
        subset_root=subset_root,
        image_to_lines=train_annotations,
    )
    val_count, val_objects = process_split(
        split_name="val",
        subset_size=args.val_size,
        source_images_root=raw_images_root,
        subset_root=subset_root,
        image_to_lines=val_annotations,
    )

    logger.info("=" * 40)
    logger.info("Subset preparation complete")
    logger.info("Output root: %s", subset_root)
    logger.info("Train images: %d | Train objects: %d", train_count, train_objects)
    logger.info("Val images: %d | Val objects: %d", val_count, val_objects)
    logger.info("=" * 40)


if __name__ == "__main__":
    main()
