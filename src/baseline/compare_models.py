"""Compare TextRank and the saved K3 zero-shot and LoRA predictions for all three length modes on identical data."""
import argparse
import csv
import hashlib
import io
import json
import platform
import zipfile
from pathlib import Path
from statistics import mean
from importlib.metadata import version

from .evaluator import corpus_bleu_score, metric_tokens, rouge_scores
from .textrank import summarize_textrank, split_sentences

K3_MEMBER = "test_k3_outputs_200.csv"
K1_MEMBER = "proje/data/test_clean.csv"
LORA_COLUMNS = {
    "Fine-tuned mT5 (LoRA, kisa)": "lora_kisa",
    "Fine-tuned mT5 (LoRA, orta)": "lora_orta",
    "Fine-tuned mT5 (LoRA, uzun)": "lora_uzun",
}
ZERO_SHOT_COLUMNS = {
    "Zero-Shot mT5 (kisa)": "zero_shot_kisa",
    "Zero-Shot mT5 (orta)": "zero_shot_orta",
    "Zero-Shot mT5 (uzun)": "zero_shot_uzun",
}
PREDICTION_COLUMNS = {**LORA_COLUMNS, **ZERO_SHOT_COLUMNS}
PRIMARY_MODELS = ("TextRank", *LORA_COLUMNS)
EXPECTED_COUNT = 200
METRICS = ("ROUGE-1", "ROUGE-2", "ROUGE-L")


def read_csv(path: Path, member: str) -> list[dict[str, str]]:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            with io.TextIOWrapper(archive.open(member), encoding="utf-8-sig", newline="") as stream:
                return list(csv.DictReader(stream))
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_rows(handoff, test_rows, expected_count=EXPECTED_COUNT):
    """Require unique K3 texts and an exact, unique text/reference match in K1."""
    if len(handoff) != expected_count:
        raise ValueError(f"Expected {expected_count} K3 samples, found {len(handoff)}")
    index = {}
    for i, row in enumerate(test_rows, 1):
        pair = (row["clean_text"], row["clean_summary"])
        index.setdefault(pair, []).append(i)
    seen = set()
    matched_rows = []
    for i, row in enumerate(handoff, 1):
        for key in ("clean_text", "clean_summary", *PREDICTION_COLUMNS.values()):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"K3 sample {i}: missing or empty {key}")
        pair = (row["clean_text"], row["clean_summary"])
        if pair[0] in seen:
            raise ValueError(f"K3 sample {i}: duplicate source text")
        seen.add(pair[0])
        matches = index.get(pair, [])
        if len(matches) != 1:
            raise ValueError(f"K3 sample {i}: expected one exact K1 match, got {len(matches)}")
        matched_rows.append(matches[0])
    return matched_rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(handoff, matched_rows, sentence_count=2):
    references = [row["clean_summary"] for row in handoff]
    predictions = {
        "TextRank": [summarize_textrank(row["clean_text"], sentence_count) for row in handoff],
        **{model: [row[column] for row in handoff]
           for model, column in PREDICTION_COLUMNS.items()},
    }
    aggregate, details = [], []
    for model, summaries in predictions.items():
        scores = [rouge_scores(candidate, reference) for candidate, reference in zip(summaries, references)]
        aggregate.append({
            "model": model,
            "samples": len(handoff),
            **{metric: mean(score[metric] for score in scores) for metric in METRICS},
            "BLEU": corpus_bleu_score(summaries, references),
            "avg_summary_tokens": mean(len(metric_tokens(s)) for s in summaries),
        })
        for i, (candidate, reference, score, k1_row) in enumerate(zip(summaries, references, scores, matched_rows), 1):
            details.append({
                "sample_id": i,
                "k1_data_row": k1_row,
                "model": model,
                **score,
                "summary_tokens": len(metric_tokens(candidate)),
                "reference_tokens": len(metric_tokens(reference)),
            })
    return aggregate, details, predictions["TextRank"]


def plot_results(aggregate, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = (*METRICS, "BLEU")
    fig, ax = plt.subplots(figsize=(15, 6.5) if len(aggregate) > 4 else (11, 5.8))
    width = 0.82 / len(aggregate)
    for i, row in enumerate(aggregate):
        values = [100 * row[m] for m in metrics]
        bars = ax.bar([j + (i - (len(aggregate) - 1) / 2) * width for j in range(4)], values,
                      width=width, label=row["model"])
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8 if len(aggregate) > 4 else 9)
    ax.set_xticks(range(4), metrics)
    ax.set_ylim(0, max(100 * r[m] for r in aggregate for m in metrics) + (17 if len(aggregate) > 4 else 12))
    ax.set_ylabel("Score (0–100)")
    ax.set_title(f"{title} | {aggregate[0]['samples']} test samples")
    ax.legend(loc="upper center", ncol=3 if len(aggregate) > 4 else 2, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="K3 handoff ZIP or test_k3_outputs_200.csv")
    parser.add_argument("--test-data", type=Path, required=True, help="K1 proje.zip or test_clean.csv")
    parser.add_argument("--output", type=Path, default=Path("results/k2"))
    args = parser.parse_args()

    handoff = read_csv(args.input, K3_MEMBER)
    test_rows = read_csv(args.test_data, K1_MEMBER)
    matched_rows = validate_rows(handoff, test_rows)
    aggregate, details, textrank_predictions = evaluate(handoff, matched_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "final_metrics.csv", aggregate)
    write_csv(args.output / "per_sample_metrics.csv", details)
    write_csv(args.output / "textrank_predictions.csv", [
        {"sample_id": i, "k1_data_row": row, "textrank_summary": summary}
        for i, (row, summary) in enumerate(zip(matched_rows, textrank_predictions), 1)
    ])
    primary = [row for row in aggregate if row["model"] in PRIMARY_MODELS]
    write_csv(args.output / "primary_metrics.csv", primary)
    plot_results(aggregate, args.output / "comparison_chart.png", "TextRank vs. fine-tuned and zero-shot mT5")
    plot_results(primary, args.output / "primary_comparison_chart.png", "TextRank vs. fine-tuned mT5")
    metadata = {
        "samples": len(handoff),
        "k1_test_rows": len(test_rows),
        "exact_unique_matches": len(matched_rows),
        "k3_prediction_columns": list(PREDICTION_COLUMNS.values()),
        "primary_models": list(PRIMARY_MODELS),
        "evaluation_conditions": len(aggregate),
        "zero_shot_definition": "K3 base summarizer before additional LoRA fine-tuning",
        "textrank_sentence_count": 2,
        "one_sentence_sources": sum(len(split_sentences(r["clean_text"])) == 1 for r in handoff),
        "avg_reference_tokens": mean(len(metric_tokens(r["clean_summary"])) for r in handoff),
        "rouge": "Macro-average of per-sample word-level F1; no stemming",
        "bleu": "Corpus BLEU-4, uniform weights, no smoothing; NLTK",
        "tokenization": "Turkish-aware lowercase, Unicode word tokens, punctuation excluded",
        "score_scale": "0-1 (chart and console: 0-100)",
        "input_sha256": {"k3": sha256(args.input), "k1": sha256(args.test_data)},
        "python": platform.python_version(),
        "dependencies": {name: version(name) for name in ("numpy", "scikit-learn", "nltk", "matplotlib")},
    }
    (args.output / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"K1 matches: {len(matched_rows)}/{len(handoff)} (full K1 test set: {len(test_rows)})")
    print(f"{'Model':30} {'ROUGE-1':>8} {'ROUGE-2':>8} {'ROUGE-L':>8} {'BLEU':>8}")
    for row in aggregate:
        print(f"{row['model']:30} " + " ".join(f"{100 * row[m]:8.2f}" for m in (*METRICS, "BLEU")))
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
