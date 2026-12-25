"""Fit the paper's TF-IDF classifiers from a user-provided Financial PhraseBank ZIP."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent / "audit"


def load_csv(filename):
    with (ROOT / filename).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read_json(filename):
    return json.loads((ROOT / filename).read_text(encoding="utf8"))


def main(archive):
    source = read_json("provenance.json")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError("Use the exact archive linked in README.md. Row order must match.")
    with ZipFile(archive) as z:
        lines = z.read(source["member"]).decode(source["encoding"]).splitlines()
    items = [row.rsplit("@", 1) for row in lines]
    parts = load_csv("partitions.csv")
    split = {tag: [int(r["source_id"]) for r in parts if r["split"] == tag]
             for tag in ("train", "confirmation", "screening")}
    if len(items) != source["rows"] or any(items[int(r["source_id"])][1] != r["gold"] for r in parts):
        raise ValueError("Labels do not match the release manifest.")
    selections = read_json("training_ids.json")
    selections["tfidf_full"] = split["train"]
    grid = read_json("settings.json")["sentiment_grid"]
    ordered = {tag: load_csv(name) for tag, name in
               [("confirmation", "sentiment.csv"), ("screening", "screening.csv")]}
    print("fit                  split          macro-F1  differences from saved predictions")
    for name, idx in selections.items():
        if not set(idx).issubset(split["train"]) or len(idx) != len(set(idx)):
            raise ValueError("Invalid training IDs")
        if name != "tfidf_full" and set(idx) != {int(r["source_id"]) for r in parts if r[name] == "1"}:
            raise ValueError("Draw and membership manifest disagree")
        features = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])
        clf = make_pipeline(features, LogisticRegression(max_iter=2000))
        model = GridSearchCV(clf, grid, scoring="f1_macro", n_jobs=1, error_score="raise",
                             cv=StratifiedKFold(3, shuffle=True, random_state=42))
        with threadpool_limits(limits=2):
            model.fit([items[i][0] for i in idx], [items[i][1] for i in idx])
        for tag, rows in ordered.items():
            pred = model.predict([items[i][0] for i in split[tag]])
            score = f1_score([r["gold"] for r in rows], pred, average="macro")
            changes = sum(p != r[name] for p, r in zip(pred, rows))
            print(f"{name:20} {tag:14} {score:.6f}   {changes}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    main(parser.parse_args().archive)
