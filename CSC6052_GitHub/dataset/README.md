---
pretty_name: Financial News Sentiment Under Limited Supervision
license: cc-by-nc-sa-3.0
language:
  - en
task_categories:
  - text-classification
task_ids:
  - sentiment-classification
size_categories:
  - 1K<n<10K
tags:
  - finance
  - financial-phrasebank
  - evaluation
  - label-efficiency
configs:
  - config_name: confirmation
    default: true
    data_files:
      - split: test
        path: data/confirmation.csv
  - config_name: screening
    data_files:
      - split: validation
        path: data/screening.csv
  - config_name: manifest
    data_files:
      - split: train
        path: data/manifest_train.csv
      - split: validation
        path: data/manifest_screening.csv
      - split: test
        path: data/manifest_confirmation.csv
---

# Financial news sentiment under limited supervision

**Jinfu Su and Zhengwei Chen** · CSC6052 · The Chinese University of Hong Kong, Shenzhen

[Companion report](../paper/report.pdf) · [Original Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) · [Source paper](https://doi.org/10.1002/asi.23062)

## What is here?

Which negative stories would a financial analyst miss with a classifier trained on only 100 examples? This evaluation dataset pairs reference sentiment labels with saved predictions for the same English news sentences. It supports comparisons of model performance, missed warnings and false alarms. The news text is omitted. Each row uses the source archive's line index so that users with the original data can recover the text.

On the 200 confirmation sentences, Qwen3 reached **0.933 macro-F1**. Logistic regression scored 0.582 to 0.692 with 100 training labels and 0.910 with all 1,859. Qwen3 missed no negative items and raised four false alarms. The best 100-label fit by macro-F1 missed 14 and raised two. These counts describe this sample only.

## Files and splits

| Configuration | Split | Rows | Negative | Neutral | Positive | Purpose |
|---|---|---:|---:|---:|---:|---|
| confirmation | test | 200 | 25 | 126 | 49 | Main paired comparison |
| screening | validation | 200 | 23 | 124 | 53 | Preliminary task selection |
| manifest | train | 1,859 | 255 | 1,136 | 468 | Training pool and five membership flags |
| manifest | validation | 200 | 23 | 124 | 53 | Same rows as screening |
| manifest | test | 200 | 25 | 126 | 49 | Same rows as confirmation |

There are **2,259 unique source IDs**. The manifest describes the two evaluation files as well as the training set. Joining by `source_id` avoids counting any sentence twice. Screening influenced task selection. Follow-up model comparisons reuse the confirmation set.

## Field guide

| Column | Meaning |
|---|---|
| `source_id` | Zero-based line number in the original Latin-1 `Sentences_AllAgree.txt`, before deduplication |
| `template_id` | Anonymous group of sentences identical after normalization and number masking. No group crosses splits. |
| `gold` | Unanimous label from Financial PhraseBank. Negative means adverse, positive favorable and neutral no clear implication for the company or investment. |
| `qwen3` | Qwen3-8B prediction without local task tuning or examples in the prompt |
| `tfidf_full` | Prediction from logistic regression trained on 1,859 examples after cross-validation |
| `tfidf100_seed11`, `tfidf100_seed23`, `tfidf100_seed37`, `tfidf100_seed53`, `tfidf100_seed71` | In the prediction files, each column holds predictions from a separate stratified sample of 100. **In the manifest only**, 1 marks membership in that training draw and 0 means absent. |
| `finr1`, `qwen25` | Fin-R1-7B and Qwen2.5-7B-Instruct predictions on the confirmation set only |
| `default_full` | Untuned logistic regression predictions on the confirmation set, C = 1 and uniform weights |
| `split` | Manifest only. Original names are train, screening and confirmation. |

All prediction columns take the same three strings as `gold`. Do not use them as input features. The supplied predictions cover the sentiment task only. The separate relation extraction scores are documented in the companion report.

## Read the local files

From this folder, run the following with Python 3. No model download or external service is needed.

```python
import csv
with open("data/confirmation.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for key in ["qwen3", "tfidf100_seed11", "tfidf_full"]:
    missed = sum(r["gold"] == "negative" and r[key] != "negative" for r in rows)
    false = sum(r["gold"] != "negative" and r[key] == "negative" for r in rows)
    print(key, missed, false)
```

Expected pairs of misses and false alarms are (0, 4), (14, 2) and (2, 3). The companion code package contains the exact split checks, model settings and paired bootstrap in `audit/check.py` and `audit/settings.json`.

## Construction and evaluation

We used the [pinned source ZIP](https://huggingface.co/datasets/takala/financial_phrasebank/resolve/8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964/data/FinancialPhraseBank-v1.0.zip). Of 2,264 unanimously labeled sentences, five were redundant after case and whitespace normalization. We replaced numbers only for grouping, shuffled the 2,240 templates with seed 20261216 and assigned whole groups to splits without consulting labels. The five stratified training samples can overlap.

Macro-F1 averages the F1 scores of the three classes equally. Paired intervals resample the same 198 confirmation templates for both models 2,000 times. They describe test-sample variation conditional on fitted models. The intervals exclude retraining variability.

## Limits and intended use

The data support reproducibility and error analysis for English financial news. Ambiguous items were excluded, only 25 confirmation sentences were negative, and pretraining overlap is unknown. The small sample cannot establish a deployment threshold. No raw text, analyst identifiers, credentials, stock prices, filings or weights are included.

## Attribution and terms

P. Malo, A. Sinha, P. Korhonen, J. Wallenius and P. Takala. [Good debt or bad debt? Detecting semantic orientations in economic texts](https://doi.org/10.1002/asi.23062), JASIST, 2014.

The Financial PhraseBank records and the derived sentiment dataset retain [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). We removed text and duplicates, assigned partitions and training draws, and added predictions. Credit the original authors and this project, indicate modifications, and keep adaptations under the same terms for noncommercial use.

Project citation — Jinfu Su and Zhengwei Chen. *When Do LLMs Add Value in Finance? Screening Financial News with Limited Training Data.* CSC6052, 2026.
