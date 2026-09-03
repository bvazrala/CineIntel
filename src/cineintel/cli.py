import argparse

from cineintel.data import download_movielens


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cineintel")
    commands = parser.add_subparsers(dest="command", required=True)

    download = commands.add_parser("download", help="Download MovieLens Latest Small")
    download.add_argument("--force", action="store_true")

    eda = commands.add_parser("eda", help="Run the exploratory analysis")
    eda.add_argument("--window-days", type=int, default=30)

    tmdb = commands.add_parser("tmdb", help="Enrich the most-rated movies with TMDB")
    tmdb.add_argument("--limit", type=int, default=10)

    model = commands.add_parser("model", help="Fit the logistic activity models")
    model.add_argument("--window-days", type=int, default=30)
    model.add_argument("--test-size", type=float, default=0.25)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "download":
        path = download_movielens(force=args.force)
        print(f"MovieLens data is ready at {path}")
    elif args.command == "eda":
        from cineintel.eda import run_eda

        download_movielens()
        summary = run_eda(window_days=args.window_days)
        print(
            f"EDA complete: {summary['ratings']:,} ratings, "
            f"{summary['users']:,} users, {summary['catalog_movies']:,} movies"
        )
        print("Open reports/figures and reports/tables for the outputs")
    elif args.command == "model":
        from cineintel.modeling import run_activity_models

        download_movielens()
        result = run_activity_models(
            window_days=args.window_days,
            test_size=args.test_size,
        )
        comparison = result["comparison"]
        for row in comparison.itertuples():
            print(f"{row.model:30s} holdout AUC {row.holdout_auc:.3f}")
        test = result["likelihood_ratio"]
        print(
            f"Genre exposure adds {test['degrees_of_freedom']} predictors, "
            f"likelihood ratio p value {test['p_value']:.4f}"
        )
        print("Open reports/tables and reports/figures for the model outputs")
    elif args.command == "tmdb":
        from cineintel.tmdb import enrich_top_movies

        download_movielens()
        try:
            result = enrich_top_movies(limit=args.limit)
        except ValueError as error:
            parser.error(str(error))
        print(f"Saved TMDB details for {len(result)} movies")
