
import argparse
import pandas as pd
from classifier import predict_clickbait


def evaluate_csv(
    csv_path: str,
    sample_size: int = 25,
    headline_col: str = "headline",
    label_col: str = "label",
    seed: int = 42,
) -> None:
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=[headline_col, label_col]).copy()
    df[label_col] = df[label_col].astype(int)

    n = min(sample_size, len(df))
    sample_df = df.sample(n=n, random_state=seed)

    correct = 0
    mismatches = []

    print(f"Evaluating {n} random headlines from '{csv_path}' (0 = non-clickbait, 1 = clickbait)\n")
    for idx, row in sample_df.iterrows():
        headline = str(row[headline_col]).strip()
        actual = int(row[label_col])
        result = predict_clickbait(headline)
        pred = int(result["verdict"])
        prob = float(result["probability"])

        is_match = pred == actual
        if is_match:
            correct += 1
        else:
            mismatches.append((idx, headline, actual, pred, prob))

        status = "OK  " if is_match else "MISS"
        print(f"[{status}] actual={actual} | pred={pred} (p={prob:.3f}) | {headline}")

    accuracy = correct / n if n > 0 else 0.0
    print("\n" + "=" * 60)
    print(f"Accuracy on {n} sampled headlines: {correct}/{n} ({accuracy:.1%})")
    print(f"Mismatches: {len(mismatches)}")

    if mismatches:
        print("\nMismatched headlines:")
        for idx, headline, actual, pred, prob in mismatches:
            print(f"  - Row {idx}: actual={actual}, pred={pred} (p={prob:.3f}) -> {headline}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate clickbait classifier on random CSV rows.")
    parser.add_argument("csv_path", help="Path to the CSV file")
    parser.add_argument("-n", "--count", type=int, default=25, help="Number of random headlines to test")
    parser.add_argument("--headline-col", default="headline", help="Name of the headline column")
    parser.add_argument("--label-col", default="label", help="Name of the 0/1 label column")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling")
    args = parser.parse_args()

    evaluate_csv(
        csv_path=args.csv_path,
        sample_size=args.count,
        headline_col=args.headline_col,
        label_col=args.label_col,
        seed=args.seed,
    )