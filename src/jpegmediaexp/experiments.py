from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .codec import estimate_encoded_size_bytes, estimate_huffman_encoded_size_bytes, jpeg_decode, jpeg_encode
from .codec_types import ChromaSubsampling, JpegExperimentConfig
from .dataset_utils import save_default_dataset_samples
from .metrics import compression_ratio, mse, psnr


@dataclass(frozen=True)
class ExperimentPaths:
    """Directory layout for input images and experiment outputs."""

    input_dir: Path = Path("data/input")
    output_dir: Path = Path("outputs")

    @property
    def restored_dir(self) -> Path:
        return self.output_dir / "restored"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"


QUALITY_VALUES = (5, 10, 20, 30, 50, 70, 90, 95)
SUBSAMPLING_VALUES = (
    ChromaSubsampling.CS_444,
    ChromaSubsampling.CS_422,
    ChromaSubsampling.CS_420,
)


def prepare_sample_images(
    paths: ExperimentPaths = ExperimentPaths(),
    count_per_dataset: int = 10,
    size: tuple[int, int] = (256, 256),
) -> dict[str, list[Path]]:
    """Download and save normalized sample images for all default datasets."""
    return save_default_dataset_samples(paths.input_dir, count_per_dataset, size)


def run_all_experiments(paths: ExperimentPaths = ExperimentPaths()) -> pd.DataFrame:
    """Run correctness, quality, subsampling, and dataset-complexity experiments."""
    _ensure_output_dirs(paths)
    image_paths = _collect_image_paths(paths.input_dir)
    if not image_paths:
        raise FileNotFoundError(
            f"no PNG images found under {paths.input_dir}; run `jpegmediaexp prepare-data` first"
        )

    rows: list[dict[str, object]] = []
    rows.extend(_run_quality_experiment(image_paths, paths))
    rows.extend(_run_subsampling_experiment(image_paths, paths))
    rows.extend(_run_dataset_complexity_experiment(image_paths, paths))

    results = pd.DataFrame(rows)
    results_path = paths.tables_dir / "results.csv"
    results.to_csv(results_path, index=False)
    _plot_results(results, paths)
    return results


def run_correctness_checks() -> dict[str, float | bool]:
    """Run lightweight checks for reversible helper functions and high-quality codec behavior."""
    from .color import rgb_to_ycbcr, ycbcr_to_rgb
    from .dct import block_dct, block_idct
    from .entropy import decode_entropy_blocks, encode_entropy_blocks
    from .huffman import huffman_decode, huffman_encode
    from .amplitude import decode_amplitude, encode_amplitude
    from .bitstream import BitReader, BitWriter
    from .rle import rle_decode, rle_encode
    from .zigzag import inverse_zigzag, zigzag_scan

    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    rgb_roundtrip = ycbcr_to_rgb(rgb_to_ycbcr(rgb))

    block = rng.normal(0, 50, size=(8, 8))
    block_roundtrip = block_idct(block_dct(block))

    int_block = np.arange(64, dtype=np.int32).reshape(8, 8)
    vector = np.array([1, 1, 1, 0, 0, 5, 5, 0], dtype=np.int32)
    huffman_symbols = rle_encode(vector)
    huffman_encoded = huffman_encode(huffman_symbols)
    zigzag_vectors = rng.integers(-5, 6, size=(4, 64), dtype=np.int32)
    zigzag_vectors[:, 20:] = 0
    amplitudes = [-10, -3, -1, 0, 1, 3, 10]
    writer = BitWriter()
    writer.write_bits(0b101, 3)
    writer.write_bits(0b11, 2)
    reader = BitReader(writer.to_bytes(pad_bit=0))

    encoded = jpeg_encode(rgb, JpegExperimentConfig(quality=100, chroma_subsampling=ChromaSubsampling.CS_444))
    restored = jpeg_decode(encoded)

    return {
        "rgb_ycbcr_max_error": float(np.max(np.abs(rgb.astype(np.int16) - rgb_roundtrip.astype(np.int16)))),
        "dct_idct_max_error": float(np.max(np.abs(block - block_roundtrip))),
        "zigzag_exact": bool(np.array_equal(inverse_zigzag(zigzag_scan(int_block)), int_block)),
        "rle_exact": bool(np.array_equal(rle_decode(rle_encode(vector), expected_length=vector.size), vector)),
        "huffman_exact": huffman_decode(huffman_encoded.bits, huffman_encoded.code_table) == huffman_symbols,
        "jpeg_entropy_exact": bool(np.array_equal(decode_entropy_blocks(encode_entropy_blocks(zigzag_vectors)), zigzag_vectors)),
        "amplitude_exact": all(decode_amplitude(*encode_amplitude(value)) == value for value in amplitudes),
        "bitstream_exact": reader.read_bits(3) == 0b101 and reader.read_bits(2) == 0b11,
        "codec_quality100_psnr": psnr(rgb, restored),
    }


def _run_quality_experiment(image_paths: list[Path], paths: ExperimentPaths) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for image_path in image_paths:
        for quality in QUALITY_VALUES:
            config = JpegExperimentConfig(quality=quality, chroma_subsampling=ChromaSubsampling.CS_420)
            rows.append(_run_single_case(image_path, config, "quality", paths))
    return rows


def _run_subsampling_experiment(image_paths: list[Path], paths: ExperimentPaths) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for image_path in image_paths:
        for subsampling in SUBSAMPLING_VALUES:
            config = JpegExperimentConfig(quality=50, chroma_subsampling=subsampling)
            rows.append(_run_single_case(image_path, config, "subsampling", paths))
    return rows


def _run_dataset_complexity_experiment(image_paths: list[Path], paths: ExperimentPaths) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for image_path in image_paths:
        config = JpegExperimentConfig(quality=50, chroma_subsampling=ChromaSubsampling.CS_420)
        rows.append(_run_single_case(image_path, config, "dataset_complexity", paths))
    return rows


def _run_single_case(
    image_path: Path,
    config: JpegExperimentConfig,
    experiment: str,
    paths: ExperimentPaths,
) -> dict[str, object]:
    original = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8)
    encoded = jpeg_encode(original, config)
    restored = jpeg_decode(encoded)

    dataset = image_path.parent.name
    restored_name = (
        f"{experiment}_{dataset}_{image_path.stem}_q{config.quality}_"
        f"{config.chroma_subsampling.value.replace(':', '')}.png"
    )
    restored_path = paths.restored_dir / restored_name
    Image.fromarray(restored).save(restored_path)

    original_size = int(original.size)
    compressed_size = estimate_encoded_size_bytes(encoded)
    huffman_size = estimate_huffman_encoded_size_bytes(encoded)
    return {
        "experiment": experiment,
        "dataset": dataset,
        "image_name": image_path.name,
        "quality": config.quality,
        "subsampling": config.chroma_subsampling.value,
        "original_size": original_size,
        "compressed_size": compressed_size,
        "huffman_size": huffman_size,
        "compression_ratio": compression_ratio(original_size, compressed_size),
        "huffman_compression_ratio": compression_ratio(original_size, huffman_size),
        "mse": mse(original, restored),
        "psnr": psnr(original, restored),
        "restored_path": str(restored_path),
    }


def _plot_results(results: pd.DataFrame, paths: ExperimentPaths) -> None:
    quality = results[results["experiment"] == "quality"]
    if not quality.empty:
        _line_plot(quality, "quality", "psnr", "Quality vs PSNR", paths.figures_dir / "quality_vs_psnr.png")
        _line_plot(
            quality,
            "quality",
            "compression_ratio",
            "Quality vs Compression Ratio",
            paths.figures_dir / "quality_vs_compression_ratio.png",
        )

    subsampling = results[results["experiment"] == "subsampling"]
    if not subsampling.empty:
        _bar_plot(subsampling, "subsampling", "psnr", "Subsampling vs PSNR", paths.figures_dir / "subsampling_vs_psnr.png")
        _bar_plot(
            subsampling,
            "subsampling",
            "compression_ratio",
            "Subsampling vs Compression Ratio",
            paths.figures_dir / "subsampling_vs_compression_ratio.png",
        )

    complexity = results[results["experiment"] == "dataset_complexity"]
    if not complexity.empty:
        _bar_plot(complexity, "dataset", "psnr", "Dataset vs PSNR", paths.figures_dir / "dataset_vs_psnr.png")
        _bar_plot(
            complexity,
            "dataset",
            "compression_ratio",
            "Dataset vs Compression Ratio",
            paths.figures_dir / "dataset_vs_compression_ratio.png",
        )


def _line_plot(data: pd.DataFrame, x: str, y: str, title: str, output_path: Path) -> None:
    grouped = data.groupby(["dataset", x], as_index=False)[y].mean()
    plt.figure(figsize=(8, 5))
    for dataset, subset in grouped.groupby("dataset"):
        subset = subset.sort_values(x)
        plt.plot(subset[x], subset[y], marker="o", label=dataset)
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _bar_plot(data: pd.DataFrame, x: str, y: str, title: str, output_path: Path) -> None:
    grouped = data.groupby(x, as_index=False)[y].mean()
    plt.figure(figsize=(7, 5))
    plt.bar(grouped[x].astype(str), grouped[y])
    plt.title(title)
    plt.xlabel(x)
    plt.ylabel(y)
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _collect_image_paths(input_dir: Path) -> list[Path]:
    return sorted(input_dir.glob("*/*.png"))


def _ensure_output_dirs(paths: ExperimentPaths) -> None:
    paths.restored_dir.mkdir(parents=True, exist_ok=True)
    paths.tables_dir.mkdir(parents=True, exist_ok=True)
    paths.figures_dir.mkdir(parents=True, exist_ok=True)
