import argparse
from pathlib import Path
import pandas as pd
from classifier import predict_clickbait


def score_headline(headline: str) -> tuple[int, float]:
    result = predict_clickbait(headline)
    return int(result["verdict"]), float(result["probability"])


def _prompt_with_default(prompt_text: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{prompt_text}{suffix}: ").strip()
    if value:
        return value
    return default if default is not None else ""


def _prompt_optional_int(prompt_text: str) -> int | None:
    while True:
        raw = input(f"{prompt_text} [all]: ").strip()
        if not raw:
            return None
        try:
            parsed = int(raw)
            if parsed <= 0:
                print("Please enter a positive whole number, or press Enter for all rows.")
                continue
            return parsed
        except ValueError:
            print("Invalid number. Enter a positive integer or press Enter for all rows.")


def prompt_csv_options() -> dict:
    while True:
        csv_path = _prompt_with_default("CSV file path")
        if not csv_path:
            print("A CSV file path is required.")
            continue
        if not Path(csv_path).exists():
            print(f"File not found: '{csv_path}'. Please check the path and try again.")
            continue
        break

    count = _prompt_optional_int("How many headlines to score")
    headline_col = _prompt_with_default("Headline column name", default="headline")
    label_col_raw = _prompt_with_default("Optional pre-scored label column name (Enter to skip)", default="")
    label_col = label_col_raw if label_col_raw else None
    output_raw = _prompt_with_default("Optional output CSV path (Enter to skip)", default="")
    output_path = output_raw if output_raw else None

    return {
        "csv_path": csv_path,
        "sample_size": count,
        "headline_col": headline_col,
        "label_col": label_col,
        "seed": 42,
        "output_path": output_path,
    }


def run_manual_mode() -> None:
    print("Manual Input clickbait scorer started.")
    print("Type a headline to score it, type 'csv' to run a CSV batch job, or type 'quit'/'exit' to stop.\n")

    while True:
        try:
            raw = input("Headline> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Manual Input mode.")
            break

        if not raw:
            continue

        lowered = raw.lower()
        if lowered in {"quit", "exit", "q"}:
            print("Exiting Manual Input mode.")
            break

        if lowered == "csv":
            try:
                opts = prompt_csv_options()
                print()
                evaluate_csv(**opts)
                print()
            except (KeyboardInterrupt, EOFError):
                print("\nCSV prompt cancelled.\n")
            except Exception as exc:
                print(f"\nError processing CSV: {exc}\n")
            continue

        pred, prob = score_headline(raw)
        label_text = "CLICKBAIT" if pred == 1 else "NOT CLICKBAIT"
        print(f"  -> {label_text} (verdict={pred}, p={prob:.3f})\n")


def evaluate_csv(
    csv_path: str,
    sample_size: int | None = None,
    headline_col: str = "headline",
    label_col: str | None = None,
    seed: int = 42,
    output_path: str | None = None,
) -> None:
    df = pd.read_csv(csv_path)

    if headline_col not in df.columns:
        raise ValueError(f"Headline column '{headline_col}' not found. Available columns: {list(df.columns)}")

    has_labels = bool(label_col) and (label_col in df.columns)
    if label_col and not has_labels:
        print(f"Warning: label column '{label_col}' not found in '{csv_path}'. Scoring without ground-truth labels.\n")

    required_cols = [headline_col] + ([label_col] if has_labels else [])
    df = df.dropna(subset=required_cols).copy()

    if has_labels:
        df[label_col] = df[label_col].astype(int)

    if sample_size is not None:
        if sample_size <= 0:
            raise ValueError("--count must be a positive integer.")
        n = min(sample_size, len(df))
        target_df = df.sample(n=n, random_state=seed)
        print(f"Scoring {n} randomly sampled headlines from '{csv_path}'...\n")
    else:
        n = len(df)
        target_df = df
        print(f"Scoring all {n} headlines from '{csv_path}'...\n")

    correct = 0
    mismatches: list[tuple[int, str, int, int, float]] = []
    preds: list[int] = []
    probs: list[float] = []

    for idx, row in target_df.iterrows():
        headline = str(row[headline_col]).strip()
        pred, prob = score_headline(headline)
        preds.append(pred)
        probs.append(prob)

        if has_labels:
            actual = int(row[label_col])
            is_match = pred == actual
            if is_match:
                correct += 1
            else:
                mismatches.append((idx, headline, actual, pred, prob))

            status = "OK  " if is_match else "MISS"
            print(f"[{status}] actual={actual} | pred={pred} (p={prob:.3f}) | {headline}")
        else:
            label_text = "CLICKBAIT" if pred == 1 else "NOT CLICKBAIT"
            print(f"[{label_text:13s}] pred={pred} (p={prob:.3f}) | {headline}")

    if has_labels:
        accuracy = correct / n if n > 0 else 0.0
        print("\n" + "=" * 60)
        print(f"Accuracy on {n} headlines: {correct}/{n} ({accuracy:.1%})")
        print(f"Mismatches: {len(mismatches)}")

        if mismatches:
            print("\nMismatched headlines:")
            for idx, headline, actual, pred, prob in mismatches:
                print(f"  - Row {idx}: actual={actual}, pred={pred} (p={prob:.3f}) -> {headline}")
    else:
        clickbait_count = sum(preds)
        print("\n" + "=" * 60)
        print(f"Scored {n} headlines: {clickbait_count} clickbait, {n - clickbait_count} non-clickbait")

    if output_path:
        out_df = target_df.copy()
        out_df["pred_verdict"] = preds
        out_df["pred_probability"] = probs
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        print(f"\nSaved scored results to '{out_path}'.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score headlines for clickbait Manually or from a CSV file."
    )
    subparsers = parser.add_subparsers(dest="mode", help="Operating mode (default: manual)")

    # Mode 1: manual loop
    subparsers.add_parser(
        "manual",
        help="Continuously prompt for headlines and score them one by one.",
    )

    # Mode 2: CSV batch scoring / evaluation
    csv_parser = subparsers.add_parser(
        "csv",
        help="Score headlines from a CSV file (with optional ground-truth labels).",
    )
    csv_parser.add_argument("csv_path", help="Path to the CSV file")
    csv_parser.add_argument(
        "-n",
        "--count",
        type=int,
        default=None,
        help="Number of random headlines to sample (default: score all rows)",
    )
    csv_parser.add_argument(
        "--headline-col",
        default="headline",
        help="Name of the headline column (default: headline)",
    )
    csv_parser.add_argument(
        "--label-col",
        default=None,
        help="Optional name of the 0/1 ground-truth label column for accuracy evaluation",
    )
    csv_parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed when --count is used (default: 42)",
    )
    csv_parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Optional path to save scored rows as a CSV",
    )

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()

    if args.mode in (None, "manual"):
        run_manual_mode()
    elif args.mode == "csv":
        evaluate_csv(
            csv_path=args.csv_path,
            sample_size=args.count,
            headline_col=args.headline_col,
            label_col=args.label_col,
            seed=args.seed,
            output_path=args.output,
        )