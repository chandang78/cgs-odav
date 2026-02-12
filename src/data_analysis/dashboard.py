"""Streamlit dashboard for BDD100K dataset analysis."""

from pathlib import Path
from typing import Dict, Optional
import statistics
import plotly.graph_objects as go
import streamlit as st
from bdd_parser import BDD100KParser, DatasetStatistics


def get_path_signature(path_str: str):
    """Return a file-system signature for cache invalidation."""
    try:
        path = Path(path_str)
        if path.exists():
            return str(path.resolve()), path.stat().st_mtime_ns
    except Exception:
        pass
    return path_str, None


@st.cache_data(show_spinner=False, persist=True)
def load_dataset_statistics(
    split_name: str,
    annotation_path: str,
    image_dir: str,
    annotation_signature,
    image_signature,
):
    """Load and compute statistics for a dataset split with persistent caching."""
    # Signatures are intentionally part of the cache key.
    _ = annotation_signature, image_signature

    try:
        parser = BDD100KParser(annotation_path)
        parser.parse()
        stats = parser.compute_statistics(image_dir)
        return stats
    except Exception as e:
        st.error(f"Error loading {split_name} dataset: {str(e)}")
        return None


def display_statistics_cards(stats: DatasetStatistics):
    """Display only the core requested statistics."""
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(label="Total number of images", value=f"{stats.total_images:,}")

    with col2:
        st.metric(
            label="Total annotated images", value=f"{stats.total_annotated_images:,}"
        )

    with col3:
        st.metric(label="Total number of objects", value=f"{stats.total_objects:,}")

    with col4:
        st.metric(label="Number of missing BBox", value=f"{stats.missing_bbox_count:,}")


def combine_statistics(
    train_stats: DatasetStatistics, val_stats: DatasetStatistics
) -> DatasetStatistics:
    """Combine split-level statistics into a single aggregate."""
    combined_annotations = (
        train_stats.annotations_per_image + val_stats.annotations_per_image
    )
    combined_class_bbox_values = merge_nested_bbox_values(
        train_stats.class_bbox_values, val_stats.class_bbox_values
    )
    return DatasetStatistics(
        total_images=train_stats.total_images + val_stats.total_images,
        total_annotated_images=train_stats.total_annotated_images
        + val_stats.total_annotated_images,
        total_objects=train_stats.total_objects + val_stats.total_objects,
        category_counts=merge_count_maps(
            train_stats.category_counts, val_stats.category_counts
        ),
        missing_bbox_count=train_stats.missing_bbox_count
        + val_stats.missing_bbox_count,
        annotations_per_image=combined_annotations,
        min_annotations_per_image=(
            min(combined_annotations) if combined_annotations else 0
        ),
        max_annotations_per_image=(
            max(combined_annotations) if combined_annotations else 0
        ),
        weather_counts=merge_count_maps(
            train_stats.weather_counts, val_stats.weather_counts
        ),
        scene_counts=merge_count_maps(train_stats.scene_counts, val_stats.scene_counts),
        time_counts=merge_count_maps(train_stats.time_counts, val_stats.time_counts),
        traffic_light_color_counts=merge_count_maps(
            train_stats.traffic_light_color_counts, val_stats.traffic_light_color_counts
        ),
        class_bbox_values=combined_class_bbox_values,
        class_bbox_stats=compute_class_bbox_stats(combined_class_bbox_values),
        class_spatial_grid_counts=merge_spatial_grids(
            train_stats.class_spatial_grid_counts, val_stats.class_spatial_grid_counts
        ),
        class_attribute_counts=merge_nested_count_maps(
            train_stats.class_attribute_counts, val_stats.class_attribute_counts
        ),
    )


def merge_count_maps(first: Dict[str, int], second: Dict[str, int]) -> Dict[str, int]:
    """Merge two count maps by summing values per key."""
    merged = dict(first)
    for key, value in second.items():
        merged[key] = merged.get(key, 0) + value
    return merged


def merge_nested_count_maps(
    first: Dict[str, Dict[str, int]], second: Dict[str, Dict[str, int]]
) -> Dict[str, Dict[str, int]]:
    """Merge nested count maps (e.g., per-class attribute counts)."""
    merged = {outer_key: dict(inner_map) for outer_key, inner_map in first.items()}
    for outer_key, inner_map in second.items():
        if outer_key not in merged:
            merged[outer_key] = dict(inner_map)
            continue
        for inner_key, value in inner_map.items():
            merged[outer_key][inner_key] = merged[outer_key].get(inner_key, 0) + value
    return merged


def merge_nested_bbox_values(
    first: Dict[str, Dict[str, list[float]]], second: Dict[str, Dict[str, list[float]]]
) -> Dict[str, Dict[str, list[float]]]:
    """Merge per-class bbox value lists for exact combined stats."""
    merged: Dict[str, Dict[str, list[float]]] = {}
    all_classes = set(first.keys()) | set(second.keys())
    for class_name in all_classes:
        first_values = first.get(class_name, {})
        second_values = second.get(class_name, {})
        merged[class_name] = {
            "width": list(first_values.get("width", []))
            + list(second_values.get("width", [])),
            "height": list(first_values.get("height", []))
            + list(second_values.get("height", [])),
            "aspect_ratio": list(first_values.get("aspect_ratio", []))
            + list(second_values.get("aspect_ratio", [])),
        }
    return merged


def compute_class_bbox_stats(
    class_bbox_values: Dict[str, Dict[str, list[float]]],
) -> Dict[str, Dict[str, Optional[float]]]:
    """Compute min/median/max bbox stats from per-class raw values."""
    class_bbox_stats: Dict[str, Dict[str, Optional[float]]] = {}
    for class_name, metric_values in class_bbox_values.items():
        class_bbox_stats[class_name] = {}
        for metric_name in ("width", "height", "aspect_ratio"):
            values = metric_values.get(metric_name, [])
            if values:
                class_bbox_stats[class_name][f"min_{metric_name}"] = min(values)
                class_bbox_stats[class_name][f"median_{metric_name}"] = (
                    statistics.median(values)
                )
                class_bbox_stats[class_name][f"max_{metric_name}"] = max(values)
            else:
                class_bbox_stats[class_name][f"min_{metric_name}"] = None
                class_bbox_stats[class_name][f"median_{metric_name}"] = None
                class_bbox_stats[class_name][f"max_{metric_name}"] = None
    return class_bbox_stats


def merge_spatial_grids(
    first: Dict[str, list[list[int]]], second: Dict[str, list[list[int]]]
) -> Dict[str, list[list[int]]]:
    """Merge per-class 3x3 spatial grid counts."""
    merged: Dict[str, list[list[int]]] = {}
    all_classes = set(first.keys()) | set(second.keys())
    for class_name in all_classes:
        grid_one = first.get(class_name, [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
        grid_two = second.get(class_name, [[0, 0, 0], [0, 0, 0], [0, 0, 0]])
        merged[class_name] = [
            [
                grid_one[row_idx][col_idx] + grid_two[row_idx][col_idx]
                for col_idx in range(3)
            ]
            for row_idx in range(3)
        ]
    return merged


def display_annotation_distribution(stats: DatasetStatistics, split_name: str):
    """Display min/max annotation stats and annotation count histogram."""
    if not stats.annotations_per_image:
        st.info(f"No annotation-per-image data available for {split_name}.")
        return

    min_col, max_col = st.columns(2)
    with min_col:
        st.metric("Min Annotations / Image", f"{stats.min_annotations_per_image:,}")
    with max_col:
        st.metric("Max Annotations / Image", f"{stats.max_annotations_per_image:,}")

    histogram_end = stats.max_annotations_per_image
    if histogram_end == stats.min_annotations_per_image:
        histogram_end += 10

    fig = go.Figure(
        data=[
            go.Histogram(
                x=stats.annotations_per_image,
                xbins={
                    "start": stats.min_annotations_per_image,
                    "end": histogram_end,
                    "size": 10,
                },
                marker_color="#4C78A8",
            )
        ]
    )
    fig.update_layout(
        title="Annotation Count Distribution",
        title_font={"size": 18},
        xaxis_title="Annotations per image",
        yaxis_title="Number of images",
        height=360,
        bargap=0.05,
    )
    st.plotly_chart(fig, width="stretch")


def create_class_distribution_bar_chart(counts: Dict[str, int], split_name: str):
    """Create class distribution bar chart."""
    if not counts:
        return None

    sorted_items = sorted(counts.items(), key=lambda item: item[1], reverse=True)
    labels = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]
    max_value = max(values) if values else 0
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color="#4C78A8",
                text=values,
                textposition="outside",
                cliponaxis=False,
            )
        ]
    )
    fig.update_layout(
        title="Class Distribution",
        title_font={"size": 18},
        xaxis_title="Class",
        yaxis_title="Object count",
        xaxis={"tickangle": -45},
        yaxis={"range": [0, max_value * 1.2 if max_value > 0 else 1]},
        height=460,
        margin=dict(t=90, l=40, r=20, b=110),
    )
    return fig


def get_attribute_colors(labels: list[str], attribute_type: str) -> list[str]:
    """Return stable, sensible colors for known attribute categories."""
    default_palette = [
        "#4E79A7",
        "#F28E2B",
        "#59A14F",
        "#E15759",
        "#B07AA1",
        "#76B7B2",
        "#EDC948",
        "#FF9DA7",
    ]
    undefined_color = "#BDBDBD"

    weather_colors = {
        "sunny": "#FDB813",
        "clear": "#56B4E9",
        "overcast": "#9E9E9E",
        "cloudy": "#90A4AE",
        "rainy": "#4FC3F7",
        "snowy": "#E0F2F1",
        "foggy": "#B0BEC5",
        "undefined": undefined_color,
    }
    scene_colors = {
        "city street": "#4E79A7",
        "highway": "#F28E2B",
        "residential": "#59A14F",
        "parking lot": "#AF7AA1",
        "gas stations": "#E15759",
        "tunnel": "#79706E",
        "undefined": undefined_color,
    }
    time_colors = {
        "daytime": "#FFD54F",
        "dawn/dusk": "#FF8A65",
        "night": "#5C6BC0",
        "undefined": undefined_color,
    }
    class_attribute_colors = {
        "truncated": "#E15759",
        "occluded": "#F28E2B",
        "undefined": undefined_color,
    }
    traffic_light_colors = {
        "red": "#E15759",
        "yellow": "#EDC948",
        "green": "#59A14F",
        "none": "#9E9E9E",
        "undefined": undefined_color,
    }

    if attribute_type == "weather":
        map_by_type = weather_colors
    elif attribute_type == "scene":
        map_by_type = scene_colors
    elif attribute_type == "class_attribute":
        map_by_type = class_attribute_colors
    elif attribute_type == "traffic_light_color":
        map_by_type = traffic_light_colors
    else:
        map_by_type = time_colors

    colors: list[str] = []
    for idx, label in enumerate(labels):
        normalized = label.strip().lower()
        color = map_by_type.get(normalized, default_palette[idx % len(default_palette)])
        colors.append(color)
    return colors


def create_attribute_pie_chart(counts: Dict[str, int], title: str, attribute_type: str):
    """Create a pie chart for image-attribute distribution."""
    if not counts:
        return None

    labels, values = zip(*sorted(counts.items(), key=lambda item: item[0].lower()))
    colors = get_attribute_colors(list(labels), attribute_type)
    fig = go.Figure(
        data=[
            go.Pie(
                labels=list(labels),
                values=list(values),
                hole=0.35,
                textinfo="label+percent",
                hovertemplate="%{label}: %{value:,} images (%{percent})<extra></extra>",
                marker={"colors": colors},
            )
        ]
    )
    fig.update_layout(
        title=title,
        title_font={"size": 18},
        height=420,
        margin=dict(t=60, l=20, r=20, b=70),
    )
    return fig


def fmt_stat(value: Optional[float]) -> str:
    """Format optional numeric stat for display."""
    if value is None:
        return "N/A"
    return f"{value:.2f}"


def create_spatial_grid_chart(grid_counts: list[list[int]], class_name: str):
    """Create a 3x3 spatial distribution grid chart with percentages."""
    total = sum(sum(row) for row in grid_counts)
    if total == 0:
        return None

    percentage_grid = []
    text_grid = []
    for row in grid_counts:
        percentage_row = []
        text_row = []
        for count in row:
            percentage = (count / total) * 100.0
            percentage_row.append(percentage)
            text_row.append(f"{percentage:.1f}%")
        percentage_grid.append(percentage_row)
        text_grid.append(text_row)

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=percentage_grid,
                # Use explicit cell edges so tile sizes follow 30/40/30 and 25/50/25.
                x=[0, 30, 70, 100],
                y=[0, 25, 75, 100],
                colorscale="Blues",
                xgap=2,
                ygap=2,
                text=text_grid,
                texttemplate="%{text}",
                hovertemplate=("Percentage: %{z:.2f}%<extra></extra>"),
            )
        ]
    )
    fig.update_layout(
        title=f"{class_name}: Spatial Distribution (BBox Center)",
        title_font={"size": 18},
        xaxis_title="Horizontal regions",
        yaxis_title="Vertical regions",
        xaxis={
            "range": [0, 100],
            "tickmode": "array",
            "tickvals": [15, 50, 85],
            "ticktext": ["Left (30%)", "Center (40%)", "Right (30%)"],
        },
        yaxis={
            "range": [0, 100],
            "tickmode": "array",
            "tickvals": [12.5, 50, 87.5],
            "ticktext": ["Top (25%)", "Middle (50%)", "Bottom (25%)"],
            "autorange": "reversed",
        },
        height=460,
        plot_bgcolor="white",
        margin=dict(t=70, l=30, r=20, b=40),
    )
    return fig


def display_class_statistics(stats: DatasetStatistics, split_name: str):
    """Display class distribution, bbox stats, and class attribute pie chart."""
    st.markdown("")
    st.subheader("Class Statistics")

    class_bar = create_class_distribution_bar_chart(stats.category_counts, split_name)
    if class_bar:
        st.plotly_chart(class_bar, width="stretch")
    else:
        st.info("No class distribution data available.")
        return

    class_names = sorted(stats.category_counts.keys())
    selected_class = st.selectbox(
        "Select class",
        options=class_names,
        key=f"{split_name.lower()}_class_selector",
    )

    bbox_stats = stats.class_bbox_stats.get(selected_class, {})
    width_col, height_col, ar_col = st.columns(3)
    with width_col:
        st.metric(
            "Width (Min / Median / Max)",
            f"{fmt_stat(bbox_stats.get('min_width'))} / "
            f"{fmt_stat(bbox_stats.get('median_width'))} / "
            f"{fmt_stat(bbox_stats.get('max_width'))}",
        )
    with height_col:
        st.metric(
            "Height (Min / Median / Max)",
            f"{fmt_stat(bbox_stats.get('min_height'))} / "
            f"{fmt_stat(bbox_stats.get('median_height'))} / "
            f"{fmt_stat(bbox_stats.get('max_height'))}",
        )
    with ar_col:
        st.metric(
            "AR (Min / Median / Max)",
            f"{fmt_stat(bbox_stats.get('min_aspect_ratio'))} / "
            f"{fmt_stat(bbox_stats.get('median_aspect_ratio'))} / "
            f"{fmt_stat(bbox_stats.get('max_aspect_ratio'))}",
        )

    st.markdown("")
    spatial_grid_counts = stats.class_spatial_grid_counts.get(
        selected_class, [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    )
    spatial_grid_fig = create_spatial_grid_chart(spatial_grid_counts, selected_class)
    if spatial_grid_fig:
        st.plotly_chart(spatial_grid_fig, width="stretch")
    else:
        st.info("No spatial distribution data available.")

    class_attribute_counts = stats.class_attribute_counts.get(
        selected_class, {"truncated": 0, "occluded": 0, "undefined": 0}
    )
    class_attr_fig = create_attribute_pie_chart(
        class_attribute_counts,
        f"{selected_class}: Truncated / Occluded / Undefined",
        "class_attribute",
    )
    if class_attr_fig:
        st.plotly_chart(class_attr_fig, width="stretch")
    else:
        st.info("No class attribute data available.")

    if selected_class.strip().lower() == "traffic light":
        st.markdown("")
        traffic_light_counts = stats.traffic_light_color_counts
        total_traffic_lights = sum(traffic_light_counts.values())

        def get_count(label: str) -> int:
            """Get case-insensitive count for a traffic-light color label."""
            return sum(
                value
                for key, value in traffic_light_counts.items()
                if key.strip().lower() == label
            )

        metric_cols = st.columns(6)
        metric_items = [
            ("Total", total_traffic_lights),
            ("Red", get_count("red")),
            ("Yellow", get_count("yellow")),
            ("Green", get_count("green")),
            ("None", get_count("none")),
            ("Undefined", get_count("undefined")),
        ]
        for col, (label, value) in zip(metric_cols, metric_items):
            with col:
                st.metric(label, f"{value:,}")

        st.markdown("")
        traffic_light_colors_fig = create_attribute_pie_chart(
            traffic_light_counts,
            "Traffic Light Color Distribution",
            "traffic_light_color",
        )
        if traffic_light_colors_fig:
            st.plotly_chart(traffic_light_colors_fig, width="stretch")
        else:
            st.info("No traffic light color data available.")


def display_attribute_distribution(stats: DatasetStatistics, split_name: str):
    """Display weather/scene/time distributions as pie charts."""
    st.markdown("")
    st.subheader("Image Attribute Distribution")
    weather_col, scene_col, time_col = st.columns(3)

    with weather_col:
        weather_fig = create_attribute_pie_chart(
            stats.weather_counts, "Weather", "weather"
        )
        if weather_fig:
            st.plotly_chart(weather_fig, width="stretch")
        else:
            st.info("No weather data available.")

    with scene_col:
        scene_fig = create_attribute_pie_chart(stats.scene_counts, "Scene", "scene")
        if scene_fig:
            st.plotly_chart(scene_fig, width="stretch")
        else:
            st.info("No scene data available.")

    with time_col:
        time_fig = create_attribute_pie_chart(stats.time_counts, "Time", "time")
        if time_fig:
            st.plotly_chart(time_fig, width="stretch")
        else:
            st.info("No time data available.")


def create_dashboard():
    """Create a simplified dashboard for core dataset stats."""
    st.set_page_config(
        page_title="BDD100K Dataset Analysis",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(
        """
        <style>
        button[data-baseweb="tab"] {
            font-size: 1.12rem;
            font-weight: 600;
            padding: 0.8rem 1.3rem;
        }
        div[data-baseweb="tab-list"] {
            gap: 1.2rem;
        }
        h1, h2, h3 {
            letter-spacing: 0.01em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("BDD100K Object Detection Dataset Analysis")
    _, button_col = st.columns([6, 1])
    with button_col:
        if st.button("Reload", type="secondary", use_container_width=True):
            load_dataset_statistics.clear()
            st.rerun()
    st.markdown("---")

    train_ann_path = "data/raw/labels/bdd100k_labels_images_train.json"
    val_ann_path = "data/raw/labels/bdd100k_labels_images_val.json"
    train_img_dir = "data/raw/images/train"
    val_img_dir = "data/raw/images/val"

    train_ann_sig = get_path_signature(train_ann_path)
    val_ann_sig = get_path_signature(val_ann_path)
    train_img_sig = get_path_signature(train_img_dir)
    val_img_sig = get_path_signature(val_img_dir)

    with st.spinner("Loading dataset statistics..."):
        train_stats = load_dataset_statistics(
            "Train",
            train_ann_path,
            train_img_dir,
            train_ann_sig,
            train_img_sig,
        )
        val_stats = load_dataset_statistics(
            "Validation",
            val_ann_path,
            val_img_dir,
            val_ann_sig,
            val_img_sig,
        )

    if not train_stats and not val_stats:
        st.error("Failed to load both datasets. Please check the configured paths.")
        return

    tab_train, tab_val, tab_combined = st.tabs(["Train", "Validation", "Combined"])

    with tab_train:
        if train_stats:
            display_statistics_cards(train_stats)
            st.markdown("")
            display_annotation_distribution(train_stats, "Train")
            display_attribute_distribution(train_stats, "Train")
            display_class_statistics(train_stats, "Train")
        else:
            st.warning("Train split data not available")

    with tab_val:
        if val_stats:
            display_statistics_cards(val_stats)
            st.markdown("")
            display_annotation_distribution(val_stats, "Validation")
            display_attribute_distribution(val_stats, "Validation")
            display_class_statistics(val_stats, "Validation")
        else:
            st.warning("Validation split data not available")

    with tab_combined:
        if train_stats and val_stats:
            combined_stats = combine_statistics(train_stats, val_stats)
            display_statistics_cards(combined_stats)
            st.markdown("")
            display_annotation_distribution(combined_stats, "Combined")
            display_attribute_distribution(combined_stats, "Combined")
            display_class_statistics(combined_stats, "Combined")
        else:
            st.warning(
                "Both train and validation splits are required for combined stats"
            )


if __name__ == "__main__":
    create_dashboard()
