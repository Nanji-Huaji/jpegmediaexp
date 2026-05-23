from __future__ import annotations

import argparse
import gc

from jpegmediaexp.codec_types import JpegExperimentConfig
from jpegmediaexp.dataset_utils import get_default_dataset_configs
from jpegmediaexp.experiments import ExperimentPaths, prepare_sample_images, run_all_experiments, run_correctness_checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run simplified JPEG codec experiments.")
    subparsers = parser.add_subparsers(dest="command")

    prepare_parser = subparsers.add_parser("prepare-data", help="download and save sample images")
    prepare_parser.add_argument("--count", type=int, default=10, help="sample count per dataset")
    prepare_parser.add_argument("--size", type=int, default=256, help="square image size")

    subparsers.add_parser("check", help="run lightweight correctness checks")
    subparsers.add_parser("run", help="run all experiments and save results")

    args = parser.parse_args()

    if args.command == "prepare-data":
        saved = prepare_sample_images(count_per_dataset=args.count, size=(args.size, args.size))
        for dataset, paths in saved.items():
            print(f"saved {len(paths)} images for {dataset}")
        gc.collect()
        return

    if args.command == "check":
        for name, value in run_correctness_checks().items():
            print(f"{name}: {value}")
        return

    if args.command == "run":
        results = run_all_experiments(ExperimentPaths())
        print(f"saved {len(results)} experiment rows to outputs/tables/results.csv")
        return

    config = JpegExperimentConfig()
    print(f"JPEG experiment initialized: quality={config.quality}, subsampling={config.chroma_subsampling}")
    print("Default datasets:")
    for dataset in get_default_dataset_configs().values():
        print(f"- {dataset.label}: {dataset.path} ({dataset.description})")


if __name__ == "__main__":
    main()
