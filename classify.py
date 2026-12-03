"""Suggest a label for a Vietnamese issue title using multinomial Naive Bayes."""

import argparse
import csv
import html
import math
import os
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read_rows(filename):
    with (ROOT / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def tokens(title):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", title).lower())


class Classifier:
    def __init__(self, rows):
        self.documents = Counter()
        self.words = defaultdict(Counter)
        self.vocabulary = set()
        for row in rows:
            label = row["label"]
            words = tokens(row["title"])
            self.documents[label] += 1
            self.words[label].update(words)
            self.vocabulary.update(words)

    def predict(self, title):
        known = [word for word in tokens(title) if word in self.vocabulary]
        if not known:
            return "cần xem lại"
        scores = {}
        for label, counts in self.words.items():
            denominator = counts.total() + len(self.vocabulary)
            prior = self.documents[label] / self.documents.total()
            scores[label] = math.log(prior) + sum(
                math.log((counts[word] + 1) / denominator) for word in known
            )
        ranked = sorted(scores, key=scores.get, reverse=True)
        if len(ranked) > 1 and math.isclose(scores[ranked[0]], scores[ranked[1]]):
            return "cần xem lại"
        return ranked[0]


def evaluate(model):
    rows = read_rows("test.csv")
    correct = 0
    for row in rows:
        prediction = model.predict(row["title"])
        correct += prediction == row["label"]
        print(f'{row["title"]} | Nhãn mẫu: {row["label"]} | Dự đoán: {prediction}')
    return f"Đúng {correct}/{len(rows)} tiêu đề kiểm thử ({correct / len(rows):.1%})."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("title", nargs="?", help="Tiêu đề issue tiếng Việt")
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    title = args.title if args.title is not None else os.getenv("ISSUE_TITLE")
    if title is None and not args.evaluate:
        parser.error("Nhập tiêu đề hoặc dùng --evaluate.")
    model = Classifier(read_rows("train.csv"))
    summary = []
    if title is not None:
        label = model.predict(title)
        summary.extend(["## Phân loại issue", f"<pre>{html.escape(title)}</pre>", f"**Gợi ý:** {label}"])
        print(f"Gợi ý: {label}")
    if args.evaluate:
        result = evaluate(model)
        summary.append(result)
        print(result)
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a", encoding="utf-8") as output:
            output.write("\n\n".join(summary) + "\n")


if __name__ == "__main__":
    main()
