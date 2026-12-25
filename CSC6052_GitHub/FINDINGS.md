# Which stories reach the analyst?

One sentence says that sales fell. Another says that costs fell. Only the first is likely to be bad news for the company. A real screening system must distinguish the two and decide what goes to a human reviewer.

We treated every negative prediction as a request for review. The same 200 sentences contained 25 negative cases. Here is how the review queue changed.

| Approach | Reviews | True warnings | False alarms | Missed warnings |
|---|---:|---:|---:|---:|
| Best 100-label fit by macro-F1 | 13 | 11 | 2 | 14 |
| Full training pool | 26 | 23 | 3 | 2 |
| Prompted Qwen3 | 29 | 25 | 4 | 0 |

With little training data, Qwen3 produced 16 more reviews than the first classifier. It caught 14 more true warnings and raised two more false alarms. With the full training pool, the difference fell to three reviews and two true warnings. An analyst who has little time and an analyst who cannot afford to miss a warning may value those differences differently.

The sample contains only clear-cut English news sentences. Qwen3 also made mistakes. It flagged an airline's shrinking loss as bad news even though the reference label treated the smaller loss as an improvement. Testing ambiguous cases and measuring review time would make the comparison more useful.

[Full report](paper/report.pdf) · [Code and results](README.md) · [Dataset card](dataset/README.md)
