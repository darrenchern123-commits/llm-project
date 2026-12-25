# When Do LLMs Add Value in Finance?

**Screening financial news with limited training data**  
Jinfu Su and Zhengwei Chen · Equal contribution · CSC6052, CUHK-Shenzhen

[Read the report](paper/report.pdf) · [Hugging Face dataset card](dataset/README.md) · [Results in plain language](FINDINGS.md) · [Evaluation script](audit/check.py)

A news team can prompt a language model today or train a classifier on the sentences its analysts have labeled. How much does the choice matter with 100 labels? What changes with 1,859?

## Main result

On the same 200 English news sentences, Qwen3 identified all 25 negative cases. The best 100-label classifier by macro-F1 identified 11. Its full-data counterpart identified 23. Each negative prediction is treated as an item for analyst review.

| Method | Local training labels | Macro-F1 | Missed warnings | False alarms |
|---|---:|---:|---:|---:|
| TF-IDF + logistic regression, seed 11 | 100 | 0.692 | 14 | 2 |
| TF-IDF + logistic regression, full | 1,859 | 0.910 | 2 | 3 |
| Qwen2.5-7B-Instruct | 0 | 0.901 | 1 | 4 |
| Fin-R1-7B | 0 | 0.914 | 1 | 3 |
| Qwen3-8B | 0 | **0.933** | **0** | 4 |

The five 100-label fits ranged from 0.582 to 0.692. The full-data gap was 2.37 macro-F1 points, with a paired 95% interval of −3.47 to 8.79. The 200 sentences all had unanimous labels. We cannot infer a general point at which teams should switch models.

## Reproduce the scores

Use Python 3.10 or newer. From the repository root, install NumPy if needed and run the check.

```bash
python -m pip install -r requirements.txt
python audit/check.py
```

With NumPy installed, only the second command is needed. It runs offline on a CPU and uses no credentials. It checks split separation and draw membership, then prints Table 2, the error counts and intervals for Figure 2, and the metrics for Table 4. The text-free records include model outputs. They support scoring without model downloads.

## Refit the traditional baseline

Download the [original Financial PhraseBank ZIP](https://huggingface.co/datasets/takala/financial_phrasebank/resolve/8d3fe0c36d5feec6b3cc5e455b0fcb4820fb9964/data/FinancialPhraseBank-v1.0.zip) separately. Run these commands with the archive saved outside the repository, adjusting its path as needed.

```bash
python -m pip install -r requirements-refit.txt
python refit.py ../FinancialPhraseBank-v1.0.zip
```

The script checks the exact source archive, restores the original training order, fits word and character TF-IDF within each fold and selects logistic regression parameters by macro-F1. Six training sets, eight settings and three folds give 144 cross-validation fits followed by six refits. The last column compares each rerun to saved predictions. The verification run recorded zero differences across both evaluation splits. See [the run log](verification/refit.txt). Different library or solver versions can affect fitted predictions.

## Data and model sources

- [Dataset card and split definitions](dataset/README.md) · [Financial PhraseBank](https://huggingface.co/datasets/takala/financial_phrasebank) · [REFinD via FLaME](https://github.com/gtfintechlab/FLaME/tree/39126aa7c60f6dd4ca04b43651f5a5955f0d0e1d/data/REFinD)
- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) · [Qwen2.5-7B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF) · [Fin-R1](https://huggingface.co/SUFE-AIFLM-Lab/Fin-R1) · [Fin-R1 GGUF](https://huggingface.co/mradermacher/Fin-R1-GGUF)
- [Prompt and tuning settings](audit/settings.json) · [Quantized weight filenames and checksums](audit/models.json) · [Source revision](audit/provenance.json) · [Training order](audit/training_ids.json)

The Qwen3 link identifies its model family. Its quantized file hash is recorded, but a download revision for that file is unavailable. The reported local runs used llama.cpp, a 4,096-token context, Q4_K_M weights and an 8 GB RTX 5060 Ti. Sentiment responses used temperature 0 and at most 32 tokens. Relation responses used 0.2 and 64 tokens.

## Interpretation and scope

- The manifest covers 2,259 unique sentences. Screening guided task choice. Results use the separate confirmation split. Bootstrap intervals use 2,000 paired resamples of 198 groups, conditional on fixed model fits.
- For relation extraction, [relation.csv](audit/relation.csv) has 200 rows. Gold 0 means no relation and 1 means a relation. A prediction of 0 means none, 1 an exact positive match, and 2 a wrong positive prediction. The encoding retains accuracy and positive micro-F1 without exposing filing text. The TF-IDF lead over Qwen3 was 2.74 points with a 95% interval of −3.78 to 9.20.
- The package covers metric recomputation and retraining of the sentiment baseline. It excludes raw sentences, licensed prices, weights, LLM inference and retraining of relation models. The separate stock study is described in the report.

## Report and attribution

[LaTeX source](paper/main.tex) builds with pdfLaTeX. Run `pdflatex main.tex` twice from the paper folder. Repository links are configured in [resources.tex](paper/resources.tex). All data and code links above work locally when the repository is kept intact, except for explicitly external sources.

Jinfu Su and Zhengwei Chen. *When Do LLMs Add Value in Finance? Screening Financial News with Limited Training Data.* CSC6052, 2026. ChatGPT assisted with writing, analysis code, figure preparation and score checks.

Financial PhraseBank was developed by P. Malo, A. Sinha, P. Korhonen, J. Wallenius and P. Takala. [Original paper](https://doi.org/10.1002/asi.23062). The derived sentiment records retain [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Changes include deduplication, group-based splitting, omission of text and addition of predictions. See the [REFinD paper](https://doi.org/10.1145/3539618.3591911) for attribution of the relation task. No rights to third-party weights, raw texts or financial databases are granted here.
