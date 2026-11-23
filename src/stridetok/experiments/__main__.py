import argparse
from pathlib import Path

from .utils import ensure_cuda_available, apply_global_settings, get_environment_info, save_csv, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="StrideTok Paper Experiments")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run classification, figures, and resource scaling benchmarks",
    )
    parser.add_argument(
        "--classification",
        action="store_true",
        help="Train and evaluate DatasetTestSuite across Haystack, AG News, and Genomics",
    )
    parser.add_argument(
        "--figures",
        action="store_true",
        help="Render qualitative tokenization trajectory figures from saved checkpoints",
    )
    parser.add_argument(
        "--resources",
        action="store_true",
        help="Run parameter annexure and 2-pass vs. 1-pass VRAM/FLOPs scaling benchmark",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="saved_models",
        help="Directory to save/load .pt model checkpoints",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory to write JSON/CSV tables and PDF/PNG figures",
    )
    return parser.parse_args()


def main() -> None:
    ensure_cuda_available()
    apply_global_settings()

    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    save_json(get_environment_info(), args.output_dir / "environment_info.json")
    run_all = args.all or not (args.classification or args.figures or args.resources)

    if run_all or args.classification:
        from .classification import DatasetTestSuite

        suite = DatasetTestSuite(
            test_on_val=False,
            split_ratio=0.20,
            padding_idx=0,
            rng_seed_high_precision=False,
            save_models=True,
            models_dirpath=args.models_dir,
        )

        summary = suite.run_all()
        save_json(summary, args.output_dir / "dataset_test_results.json")
        save_csv(summary, args.output_dir / "dataset_test_results.csv")

    if run_all or args.figures:
        if not Path(args.models_dir).is_dir():
            raise FileNotFoundError(
                f"Checkpoint directory '{args.models_dir}' not found. "
                "Run with --classification first."
            )

        from .visualization import TokenizationTest

        tok_test = TokenizationTest(models_dirpath=args.models_dir)

        ag_cmp = tok_test.tokenize_compare(
            run_names=[
                "ag_news_S384_L8_K96_4x_fixed_4",
                "ag_news_S384_L8_K96_4x_random",
                "ag_news_S384_L8_K96_4x_neural_MLP",
                "ag_news_S384_L8_K96_4x_neural_CONV",
            ],
            dataset_name="ag_news",
            split="test",
            sample_idx=42,
        )
        tok_test.plot(
            ag_cmp,
            save_path=str(figures_dir / "agnews_all_selectors_4x.png"),
            show=False,
        )

        promoters_cmp = tok_test.tokenize_compare(
            run_names=[
                "human_nontata_promoters_S256_L8_K64_4x_neural_MLP",
                "human_nontata_promoters_S256_L8_K64_4x_neural_CONV",
            ],
            dataset_name="human_nontata_promoters",
            split="test",
            sample_idx=42,
        )
        coding_cmp = tok_test.tokenize_compare(
            run_names=[
                "coding_vs_intergenomic_S256_L8_K64_4x_neural_MLP",
                "coding_vs_intergenomic_S256_L8_K64_4x_neural_CONV",
            ],
            dataset_name="coding_vs_intergenomic",
            split="test",
            sample_idx=42,
        )
        tok_test.plot(
            promoters_cmp + coding_cmp,
            save_path=str(figures_dir / "genomics_neural_selectors.png"),
            show_whitespace=False,
            show=False,
        )

    if run_all or args.resources:
        from .resources import TrainingResourceBenchmark

        bench = TrainingResourceBenchmark(
            chunk_length=16,
            compression_ratio=8,
            selector_d_model=128,
            out_d_model=256,
            bias=False,
            batch_size=1,
        )
        param_reports = bench.print_parameter_annexure(["neural:MLP", "neural:CONV"])
        res = bench.run(
            seq_lengths=[512, 1024, 2048, 4096, 8192, 16384, 32768],
            selector_types=["neural:MLP", "neural:CONV"],
            include_1pass_baseline=True,
            verify_determinism=True,
        )
        bench.print_scaling_summary(res)
        save_json(
            {"parameters": param_reports, "scaling": res},
            args.output_dir / "resource_benchmark_results.json",
        )
        bench.plot(
            res,
            y_mode="relative",
            save_path=str(figures_dir / "stridetok_relative_scaling.pdf"),
            show=False,
        )


if __name__ == "__main__":
    main()
