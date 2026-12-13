# Final-Project-IT-113

**AI/ML-Based Phishing Email Threat Detection** — IT113 Information Assurance and Security 2, final term project.

The whole system is one notebook, [`phishing_detection.ipynb`](phishing_detection.ipynb). It explores a public labeled email corpus, runs a threat and vulnerability assessment (AI-drafted indicators checked against the data), trains TF-IDF + Logistic Regression and TF-IDF + Multinomial Naive Bayes classifiers, evaluates them (accuracy, precision, recall, F1, ROC-AUC, confusion matrices, 5-fold CV), tests them on real phishing from another source, and shows the effect of retraining as a mitigation.

## Results at a glance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Nazario phishing detected |
|---|---|---|---|---|---|---|
| LogReg (TF-IDF + indicators) | 0.9960 | 0.9952 | 0.9977 | 0.9965 | 0.9995 | 18.3% |
| Naive Bayes (TF-IDF) | 0.9865 | 0.9993 | 0.9764 | 0.9877 | 0.9997 | 0.6% |
| LogReg retrained with half of Nazario | 0.9955 | 0.9934 | 0.9986 | 0.9960 | 0.9997 | 96.0% (held-out half) |

Main finding: near-perfect scores on the CEAS-2008 test set, but the CEAS-only models miss most modern phishing, because CEAS "malicious" mail is mostly 2008 spam. Retraining with real phishing examples fixes most of that gap. Full numbers are in `results/metrics.json`.

## How to run

You need Python 3.11 or newer. `requirements.txt` pins the exact library versions that produced the committed results (tested on Python 3.11.9); other versions run fine but can shift the Logistic Regression numbers slightly.

```bash
git clone https://github.com/ClideHiraji/Final-Project-IT-113.git
cd Final-Project-IT-113
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook phishing_detection.ipynb   # then Kernel > Restart & Run All
```

Or run it headless:

```bash
jupyter nbconvert --to notebook --execute --inplace phishing_detection.ipynb
```

Or as a plain script (same code, exported from the notebook): `python phishing_detection.py`.

To test the model on an email of your own, use `check_email(sender, subject, body)` in Section 10 of the notebook.

A full run takes about 2 minutes on a laptop (no GPU needed). Results are seeded (`RANDOM_STATE = 42`), so re-runs give the same numbers. The notebook writes:

- `figures/*.png`: charts used in the report and slides
- `results/metrics.json`: all metrics

**Google Colab:** upload the notebook, then upload the `data/` folder (or run `!git clone` of this repo and `%cd Final-Project-IT-113`) before running all cells.

## Data

Both files are in `data/` (gzip-compressed CSV, read directly by pandas). They come from the curated phishing email datasets of Champa, Rabbi and Zibran (2024), also distributed on Kaggle as the *Phishing Email Dataset*.

| File | Rows | Use | Labels |
|---|---|---|---|
| `CEAS_08.csv.gz` | 39,154 | train / test | 21,842 malicious (1), 17,312 legitimate (0) |
| `Nazario.csv.gz` | 1,565 (1,563 after dropping 2 placeholder rows) | external test only | all phishing (1) |

Columns: `sender, receiver, date, subject, body, urls, label`.

SHA-256 of the uncompressed CSVs: CEAS_08 `22375e7d5f5a8229dbe987914ee9b3705656c590038662a7df6054629b376074`, Nazario `b8fbc4158fbdfaff1ed98584c43d72e283c6352d7ade4d457d34c1d79488d184`.

## Repository layout

```
phishing_detection.ipynb   the full analysis and models
data/                      datasets
figures/                   generated charts
results/metrics.json       generated metrics
requirements.txt
```

## AI use

An LLM (Claude) helped draft the threat hypotheses, indicator rules, code and text. Every indicator is validated against the data in the notebook, and every number comes from running the code. See the AI use and ethics statement at the end of the notebook.
