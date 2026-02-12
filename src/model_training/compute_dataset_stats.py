"""
Compute basic statistics for the YOLO subset dataset.

Expected dataset layout (created by prepare_dataset.py):
data/
  bdd_yolo_subset/
    images/
      train/*.jpg
      val/*.jpg
    labels/
      train/*.txt
      val/*.txt
"""

from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, Tuple

CLASS_ID_TO_NAME: Dict[int, str] = {
    0: "car",
    1: "bus",
    2: "train",
    3: "person",
    4: "rider",
    5: "traffic light",
    6: "traffic sign",
    7: "truck",
    8: "bike",
    9: "motor",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_project_root() -> Path:
    """Return project root based on this file location."""
    return Path(__file__).resolve().parents[2]


def iter_split_dirs(root: Path) -> Iterable[Tuple[Path, Path]]:
    """
    Yield matching image/label split directories.

    Example yielded pair:
      (data/bdd_yolo_subset/images/train, data/bdd_yolo_subset/labels/train)
    """
    images_root = root / "images"
    labels_root = root / "labels"

    if not images_root.exists():
        raise FileNotFoundError(f"Images directory not found: {images_root}")
    if not labels_root.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_root}")

    for image_split_dir in sorted(
        path for path in images_root.iterdir() if path.is_dir()
    ):
        label_split_dir = labels_root / image_split_dir.name
        if not label_split_dir.exists() or not label_split_dir.is_dir():
            # Skip image split if matching labels split is missing.
            continue
        yield image_split_dir, label_split_dir


def parse_label_line(line: str) -> int:
    """
    Parse a YOLO label line and return class id.

    Expected format:
      class_id x_center y_center width height
    """
    stripped = line.strip()
    if not stripped:
        raise ValueError("Empty label line")

    parts = stripped.split()
    if len(parts) != 5:
        raise ValueError(f"Invalid YOLO label format: {line!r}")

    return int(parts[0])


def compute_split_stats(
    image_split_dir: Path, label_split_dir: Path
) -> Tuple[int, int, Counter]:
    """Compute image count, annotation count, and class counts for one split."""
    image_count = 0
    annotation_count = 0
    class_counts: Counter = Counter()

    split_images = [
        path
        for path in image_split_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    image_count = len(split_images)

    for label_file in sorted(label_split_dir.glob("*.txt")):
        with label_file.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                if not raw_line.strip():
                    continue
                class_id = parse_label_line(raw_line)
                annotation_count += 1
                class_counts[class_id] += 1

    return image_count, annotation_count, class_counts


def print_class_counts(class_counts: Counter) -> None:
    """Print class counts in a consistent format."""
    print("Class count:")
    if not class_counts:
        print("  (no annotations found)")
        return

    for class_id in sorted(class_counts):
        class_name = CLASS_ID_TO_NAME.get(class_id, f"unknown_{class_id}")
        print(f"  {class_id} ({class_name}): {class_counts[class_id]}")


def main() -> None:
    """Compute and print dataset stats to terminal."""
    dataset_root = get_project_root() / "data" / "bdd_yolo_subset"
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    total_images = 0
    total_annotations = 0
    total_class_counts: Counter = Counter()

    print("=" * 40)
    print("BDD YOLO Subset Stats")
    print(f"Dataset root: {dataset_root}")
    print("-" * 40)

    for image_split_dir, label_split_dir in iter_split_dirs(dataset_root):
        split_name = image_split_dir.name
        split_images, split_annotations, split_class_counts = compute_split_stats(
            image_split_dir, label_split_dir
        )

        total_images += split_images
        total_annotations += split_annotations
        total_class_counts.update(split_class_counts)

        print(f"{split_name.upper()} Stats")
        print(f"Total no of images: {split_images}")
        print(f"Total no of annotations: {split_annotations}")
        print_class_counts(split_class_counts)
        print("-" * 40)

    print("OVERALL Stats")
    print(f"Total no of images: {total_images}")
    print(f"Total no of annotations: {total_annotations}")
    print_class_counts(total_class_counts)
    print("=" * 40)


if __name__ == "__main__":
    main()
