# Pipeline 1: Buzz or Mute?

Can a model decide, from only the first five emails a newsletter sends me, whether that sender deserves to buzz my phone in the future?

The full write-up, code and outputs are in **[CS156_Assignment.ipynb](CS156_Assignment.ipynb)**.

![pipeline](figures/pipeline.png)

## Headline result

Scored by net buzzes saved (buzzes avoided minus 20 for every wanted email missed), over 76 newsletter senders with leave-one-sender-out evaluation:

| Condition | Share of best possible score |
|---|---|
| Mute all newsletters | 80% |
| Rule: buzz if I opened any of the first 5 | 81% |
| A. Naive Bayes on email text | 50% |
| B. Logistic regression on my early behaviour | 92% |
| C. Logistic regression on behaviour + text | 93% |

## Files

| File | What it does |
|---|---|
| `parse_gmail.py` | Turns a Google Takeout `.mbox` into `emails.csv` and `dataset.csv`. Standard library only, parallel. |
| `CS156_Assignment.ipynb` | Features, models, evaluation, figures and the write-up. Already run, with all outputs. |
| `figures/` | Figures used in the notebook, plus the script that draws the pipeline diagram. |
| `requirements.txt` | Packages needed for the notebook. |

## Reproducing it

1. Export Gmail from [Google Takeout](https://takeout.google.com) (Mail only, `.mbox`).
2. Parse it:
   ```
   python3 parse_gmail.py "All mail Including Spam and Trash.mbox"
   ```
3. Copy `gmail_out/dataset.csv` to `data/dataset.csv`.
4. `pip install -r requirements.txt`, then run `CS156_Assignment.ipynb` top to bottom.

## Privacy

The email data itself is **not** in this repository (`data/` is git-ignored), because it contains the text of personal emails. The notebook only shows aggregate numbers, sender addresses of companies and common words.
