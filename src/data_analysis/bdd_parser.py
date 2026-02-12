"""
BDD100K Dataset Parser.

This module provides classes and utilities to parse BDD100K object detection
dataset annotations.
"""

import json
import logging
import statistics
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Dict, List, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class BoundingBox:
    """Represents a 2D bounding box."""

    x1: float
    y1: float
    x2: float
    y2: float

    @classmethod
    def from_dict(cls, box_dict: Optional[Dict]) -> Optional["BoundingBox"]:
        """
        Create BoundingBox from dictionary.

        Args:
            box_dict: Dictionary containing box2d coordinates.

        Returns:
            BoundingBox instance or None if data is invalid.
        """
        if not box_dict:
            return None
        try:
            return cls(
                x1=float(box_dict.get("x1", 0)),
                y1=float(box_dict.get("y1", 0)),
                x2=float(box_dict.get("x2", 0)),
                y2=float(box_dict.get("y2", 0)),
            )
        except (ValueError, TypeError) as e:
            logger.warning(f"Failed to parse bounding box: {e}")
            return None


@dataclass
class ObjectAttributes:
    """Attributes specific to detected objects."""

    occluded: Optional[bool] = None
    truncated: Optional[bool] = None
    traffic_light_color: Optional[str] = None

    @classmethod
    def from_dict(cls, attr_dict: Optional[Dict]) -> "ObjectAttributes":
        """
        Create ObjectAttributes from dictionary.

        Args:
            attr_dict: Dictionary containing object attributes.

        Returns:
            ObjectAttributes instance with available attributes.
        """
        if not attr_dict:
            return cls()
        return cls(
            occluded=attr_dict.get("occluded"),
            truncated=attr_dict.get("truncated"),
            traffic_light_color=attr_dict.get("trafficLightColor"),
        )


@dataclass
class DetectedObject:
    """Represents a detected object in an image."""

    category: str
    bbox: Optional[BoundingBox]
    attributes: ObjectAttributes
    object_id: Optional[int] = None

    @classmethod
    def from_dict(cls, label_dict: Dict) -> Optional["DetectedObject"]:
        """
        Create DetectedObject from dictionary.

        Args:
            label_dict: Dictionary containing label information.

        Returns:
            DetectedObject instance or None if category is missing.
        """
        category = label_dict.get("category")
        if not category:
            logger.warning("Label missing 'category' field")
            return None

        bbox = BoundingBox.from_dict(label_dict.get("box2d"))
        attributes = ObjectAttributes.from_dict(label_dict.get("attributes"))

        return cls(
            category=category,
            bbox=bbox,
            attributes=attributes,
            object_id=label_dict.get("id"),
        )


@dataclass
class ImageAttributes:
    """Attributes specific to an image."""

    weather: Optional[str] = None
    scene: Optional[str] = None
    timeofday: Optional[str] = None

    @classmethod
    def from_dict(cls, attr_dict: Optional[Dict]) -> "ImageAttributes":
        """
        Create ImageAttributes from dictionary.

        Args:
            attr_dict: Dictionary containing image attributes.

        Returns:
            ImageAttributes instance with available attributes.
        """
        if not attr_dict:
            return cls()
        return cls(
            weather=attr_dict.get("weather"),
            scene=attr_dict.get("scene"),
            timeofday=attr_dict.get("timeofday"),
        )


@dataclass
class ImageAnnotation:
    """Complete annotation for a single image."""

    name: str
    attributes: ImageAttributes
    objects: List[DetectedObject] = field(default_factory=list)
    timestamp: Optional[int] = None

    @classmethod
    def from_dict(cls, img_dict: Dict) -> Optional["ImageAnnotation"]:
        """
        Create ImageAnnotation from dictionary.

        Args:
            img_dict: Dictionary containing image annotation.

        Returns:
            ImageAnnotation instance or None if name is missing.
        """
        name = img_dict.get("name")
        if not name:
            logger.warning("Image annotation missing 'name' field")
            return None

        attributes = ImageAttributes.from_dict(img_dict.get("attributes"))
        timestamp = img_dict.get("timestamp")

        # Parse objects, filtering out any that fail to parse
        objects = []
        labels = img_dict.get("labels", [])
        for label in labels:
            # Skip segmentation data - we only care about box2d
            if "box2d" in label:
                obj = DetectedObject.from_dict(label)
                if obj:
                    objects.append(obj)

        return cls(
            name=name, attributes=attributes, objects=objects, timestamp=timestamp
        )


@dataclass
class DatasetStatistics:
    """Statistics computed from the dataset."""

    total_images: int = 0
    total_annotated_images: int = 0
    total_objects: int = 0
    category_counts: Dict[str, int] = field(default_factory=dict)
    missing_bbox_count: int = 0
    annotations_per_image: List[int] = field(default_factory=list)
    min_annotations_per_image: int = 0
    max_annotations_per_image: int = 0
    weather_counts: Dict[str, int] = field(default_factory=dict)
    scene_counts: Dict[str, int] = field(default_factory=dict)
    time_counts: Dict[str, int] = field(default_factory=dict)
    traffic_light_color_counts: Dict[str, int] = field(default_factory=dict)
    class_bbox_values: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)
    class_bbox_stats: Dict[str, Dict[str, Optional[float]]] = field(
        default_factory=dict
    )
    class_attribute_counts: Dict[str, Dict[str, int]] = field(default_factory=dict)
    class_spatial_grid_counts: Dict[str, List[List[int]]] = field(default_factory=dict)


class BDD100KParser:
    """Parser for BDD100K dataset annotations."""

    def __init__(
        self, annotation_path: str, image_width: int = 1280, image_height: int = 720
    ):
        """
        Initialize the parser.

        Args:
            annotation_path: Path to the annotation JSON file.
            image_width: Dataset image width used for spatial binning.
            image_height: Dataset image height used for spatial binning.
        """
        self.annotation_path = Path(annotation_path)
        self.annotations: List[ImageAnnotation] = []
        self.image_width = image_width
        self.image_height = image_height

    def parse(self) -> List[ImageAnnotation]:
        """
        Parse the annotation file.

        Returns:
            List of ImageAnnotation objects.

        Raises:
            FileNotFoundError: If annotation file doesn't exist.
            json.JSONDecodeError: If annotation file is not valid JSON.
        """
        if not self.annotation_path.exists():
            raise FileNotFoundError(
                f"Annotation file not found: {self.annotation_path}"
            )

        logger.info(f"Parsing annotations from {self.annotation_path}")

        with open(self.annotation_path, "r") as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("Expected annotation file to contain a list of images")

        parsed_count = 0
        failed_count = 0

        for img_dict in data:
            annotation = ImageAnnotation.from_dict(img_dict)
            if annotation:
                self.annotations.append(annotation)
                parsed_count += 1
            else:
                failed_count += 1

        logger.debug(f"Parsed {parsed_count} image annotations")
        if failed_count > 0:
            logger.warning(
                f"Failed to parse {failed_count} image annotations due to missing name field"
            )

        return self.annotations

    def compute_statistics(self, images_dir: Optional[str] = None) -> DatasetStatistics:
        """
        Compute statistics from parsed annotations.

        Args:
            images_dir: Optional path to images directory (ignored, kept for compatibility).

        Returns:
            DatasetStatistics object containing computed statistics.
        """
        stats = DatasetStatistics()
        stats.total_annotated_images = len(self.annotations)
        class_bbox_accumulator: Dict[str, Dict[str, List[float]]] = {}

        def normalize_attribute(value: Optional[str]) -> str:
            """Normalize missing/blank attributes into a stable label."""
            if value is None:
                return "Undefined"
            normalized = str(value).strip()
            return normalized if normalized else "Undefined"

        # Compute image-level attribute distribution and object-level statistics
        for annotation in self.annotations:
            annotation_object_count = len(annotation.objects)
            stats.annotations_per_image.append(annotation_object_count)
            weather = normalize_attribute(annotation.attributes.weather)
            scene = normalize_attribute(annotation.attributes.scene)
            time_of_day = normalize_attribute(annotation.attributes.timeofday)

            stats.weather_counts[weather] = stats.weather_counts.get(weather, 0) + 1
            stats.scene_counts[scene] = stats.scene_counts.get(scene, 0) + 1
            stats.time_counts[time_of_day] = stats.time_counts.get(time_of_day, 0) + 1

            for obj in annotation.objects:
                stats.total_objects += 1

                # Count categories
                category = obj.category
                stats.category_counts[category] = (
                    stats.category_counts.get(category, 0) + 1
                )
                if category.strip().lower() == "traffic light":
                    traffic_light_color = normalize_attribute(
                        obj.attributes.traffic_light_color
                    )
                    stats.traffic_light_color_counts[traffic_light_color] = (
                        stats.traffic_light_color_counts.get(traffic_light_color, 0) + 1
                    )
                if category not in stats.class_attribute_counts:
                    stats.class_attribute_counts[category] = {
                        "truncated": 0,
                        "occluded": 0,
                        "undefined": 0,
                    }
                if category not in class_bbox_accumulator:
                    class_bbox_accumulator[category] = {
                        "width": [],
                        "height": [],
                        "aspect_ratio": [],
                    }
                if category not in stats.class_spatial_grid_counts:
                    stats.class_spatial_grid_counts[category] = [
                        [0, 0, 0],
                        [0, 0, 0],
                        [0, 0, 0],
                    ]

                if obj.attributes.truncated is True:
                    stats.class_attribute_counts[category]["truncated"] += 1
                elif obj.attributes.occluded is True:
                    stats.class_attribute_counts[category]["occluded"] += 1
                else:
                    stats.class_attribute_counts[category]["undefined"] += 1

                # Count missing bounding boxes
                if obj.bbox is None:
                    stats.missing_bbox_count += 1
                    continue

                bbox_width = max(0.0, obj.bbox.x2 - obj.bbox.x1)
                bbox_height = max(0.0, obj.bbox.y2 - obj.bbox.y1)
                class_bbox_accumulator[category]["width"].append(bbox_width)
                class_bbox_accumulator[category]["height"].append(bbox_height)
                if bbox_height > 0:
                    class_bbox_accumulator[category]["aspect_ratio"].append(
                        bbox_width / bbox_height
                    )

                center_x = (obj.bbox.x1 + obj.bbox.x2) / 2.0
                center_y = (obj.bbox.y1 + obj.bbox.y2) / 2.0
                horizontal_left = 0.30 * self.image_width
                horizontal_right = 0.70 * self.image_width
                vertical_top = 0.25 * self.image_height
                vertical_bottom = 0.75 * self.image_height

                if center_x < horizontal_left:
                    col_idx = 0
                elif center_x < horizontal_right:
                    col_idx = 1
                else:
                    col_idx = 2

                if center_y < vertical_top:
                    row_idx = 0
                elif center_y < vertical_bottom:
                    row_idx = 1
                else:
                    row_idx = 2

                stats.class_spatial_grid_counts[category][row_idx][col_idx] += 1

        if stats.annotations_per_image:
            stats.min_annotations_per_image = min(stats.annotations_per_image)
            stats.max_annotations_per_image = max(stats.annotations_per_image)

        for category, values_by_metric in class_bbox_accumulator.items():
            stats.class_bbox_values[category] = {
                "width": list(values_by_metric["width"]),
                "height": list(values_by_metric["height"]),
                "aspect_ratio": list(values_by_metric["aspect_ratio"]),
            }
            stats.class_bbox_stats[category] = {}
            for metric_name, metric_values in values_by_metric.items():
                if metric_values:
                    stats.class_bbox_stats[category][f"min_{metric_name}"] = min(
                        metric_values
                    )
                    stats.class_bbox_stats[category][f"max_{metric_name}"] = max(
                        metric_values
                    )
                    stats.class_bbox_stats[category][f"median_{metric_name}"] = (
                        statistics.median(metric_values)
                    )
                else:
                    stats.class_bbox_stats[category][f"min_{metric_name}"] = None
                    stats.class_bbox_stats[category][f"max_{metric_name}"] = None
                    stats.class_bbox_stats[category][f"median_{metric_name}"] = None

        # Compute image-level statistics
        if images_dir:
            stats.total_images = len(os.listdir(images_dir))
            logger.info(f"Total images: {stats.total_images}")

        logger.info(f"Total annotated images: {stats.total_annotated_images}")
        logger.info(f"Total objects: {stats.total_objects}")
        logger.info(f"Objects with missing bbox: {stats.missing_bbox_count}")
        logger.info(
            "Annotations per image (min/max): %s/%s",
            stats.min_annotations_per_image,
            stats.max_annotations_per_image,
        )
        logger.info(f"Weather categories: {len(stats.weather_counts)}")
        logger.info(f"Scene categories: {len(stats.scene_counts)}")
        logger.info(f"Time categories: {len(stats.time_counts)}")
        logger.info(f"Traffic light colors: {len(stats.traffic_light_color_counts)}")
        logger.info("=" * 35)

        return stats
