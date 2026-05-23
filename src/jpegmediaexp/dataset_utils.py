from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from datasets import load_dataset
from PIL import Image


@dataclass(frozen=True)
class ImageDatasetConfig:
    """Configuration for one Hugging Face image dataset used in experiments."""

    label: str
    path: str
    split: str
    image_column: str = "image"
    name: str | None = None
    description: str = ""


DEFAULT_IMAGE_DATASETS: tuple[ImageDatasetConfig, ...] = (
    ImageDatasetConfig(
        label="beans",
        path="AI-Lab-Makerere/beans",
        split="train",
        description="natural texture images with leaf details",
    ),
    ImageDatasetConfig(
        label="food101",
        path="ethz/food101",
        split="train",
        description="complex texture images with rich food details",
    ),
    ImageDatasetConfig(
        label="tiny_imagenet",
        path="zh-plus/tiny-imagenet",
        split="train",
        description="general natural object images from a small ImageNet-style dataset",
    ),
)


def get_default_dataset_configs() -> dict[str, ImageDatasetConfig]:
    """Return default experiment dataset configs indexed by label."""
    return {config.label: config for config in DEFAULT_IMAGE_DATASETS}


def load_image_dataset(config: ImageDatasetConfig, streaming: bool = True) -> Iterable[dict[str, Any]]:
    """Load a Hugging Face image dataset.

    Streaming avoids downloading full datasets when the experiment only needs a few samples.
    """
    split = config.split
    if config.name is None:
        return load_dataset(config.path, split=split, streaming=streaming)
    return load_dataset(config.path, config.name, split=split, streaming=streaming)


def dataset_image_to_rgb(example: dict[str, Any], image_column: str = "image") -> Image.Image:
    """Extract one image from a dataset example and convert it to RGB."""
    image = example[image_column]
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    return image.convert("RGB")


def resize_image(image: Image.Image, size: tuple[int, int] = (256, 256)) -> Image.Image:
    """Resize an image to a fixed size for fair JPEG parameter comparisons."""
    return image.resize(size, Image.Resampling.LANCZOS)


def save_dataset_samples(
    config: ImageDatasetConfig,
    output_dir: str | Path,
    count: int = 10,
    size: tuple[int, int] = (256, 256),
) -> list[Path]:
    """Download, normalize, and save a small sample set for JPEG experiments."""
    if count <= 0:
        raise ValueError("count must be positive")

    dataset = load_image_dataset(config, streaming=True)
    target_dir = Path(output_dir) / config.label
    target_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for index, example in enumerate(dataset):
        if index >= count:
            break
        image = dataset_image_to_rgb(example, config.image_column)
        image = resize_image(image, size)
        path = target_dir / f"{config.label}_{index:03d}.png"
        image.save(path)
        saved_paths.append(path)
    return saved_paths


def save_default_dataset_samples(
    output_dir: str | Path = "data/input",
    count_per_dataset: int = 10,
    size: tuple[int, int] = (256, 256),
) -> dict[str, list[Path]]:
    """Save samples from beans, food101, and imagenette for experiments."""
    return {
        config.label: save_dataset_samples(config, output_dir, count_per_dataset, size)
        for config in DEFAULT_IMAGE_DATASETS
    }
