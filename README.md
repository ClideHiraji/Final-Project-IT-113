# Final-Project-IT-113

**AI/ML-Based Phishing Email Threat Detection** — IT113 Information Assurance and Security 2, final term project.

The main system is [`phishing_detection.ipynb`](phishing_detection.ipynb). It explores a public labeled email corpus, runs a threat and vulnerability assessment (AI-drafted indicators checked against the data), trains TF-IDF + Logistic Regression and TF-IDF + Multinomial Naive Bayes classifiers, evaluates them (accuracy, precision, recall, F1, ROC-AUC, confusion matrices, 5-fold CV), tests them on real phishing from another source, and shows the effect of retraining as a mitigation.

## Results at a glance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Nazario phishing detected |
|---|---|---|---|---|---|---|
| LogReg (TF-IDF + indicators) | 0.9960 | 0.9952 | 0.9977 | 0.9965 | 0.9995 | 18.3% |
| Naive Bayes (TF-IDF) | 0.9865 | 0.9993 | 0.9764 | 0.9877 | 0.9997 | 0.6% |
| LogReg retrained with half of Nazario | 0.9955 | 0.9934 | 0.9986 | 0.9960 | 0.9997 | 96.0% (held-out half) |

Main finding: near-perfect scores on the CEAS-2008 test set, but the CEAS-only models miss most modern phishing, because CEAS "malicious" mail is mostly 2008 spam. Retraining with real phishing examples fixes most of that gap. Full numbers are in `results/metrics.json`.

## Improved models: six corpora, harder features, DistilBERT

Two more notebooks test whether the detector can catch phishing it has never seen, using six corpora (82,481 emails after de-duplication):

- [`extended_model.ipynb`](extended_model.ipynb): 15 engineered features (lookalike domains, URL shorteners, IP links, `@` in URLs, sender/link mismatch, HTML forms, ...) plus word and character n-grams; compares Logistic Regression, Linear SVM, Naive Bayes and Gradient Boosting; leave-one-source-out tests; low/medium/high risk levels. Runs on a laptop in about 80 minutes.
- [`distilbert_finetune.ipynb`](distilbert_finetune.ipynb): fine-tunes DistilBERT (67M parameters). Needs a GPU: open it in Google Colab, choose Runtime > Change runtime type > T4 GPU, then Run all (about 50 minutes). It downloads the data from Zenodo itself.

| Model | Parameters | Pooled test F1 (6 corpora) | Unseen Nazario phishing caught |
|---|---|---|---|
| Baseline LogReg (CEAS only) | 50 thousand | 0.9965 (CEAS test) | 18.3% |
| **Extended Logistic Regression** | 200 thousand | 0.9927 | **64.9%** |
| Extended Linear SVM | 200 thousand | 0.9941 | 61.6% |
| DistilBERT, 30,000 emails, 256 tokens | 67 million | 0.9938 | 66.0% |
| DistilBERT, all emails, 384 tokens | 67 million | 0.9962 | 61.8% |

"Unseen Nazario" means the model is trained on the other five corpora and tested on all 1,563 Nazario phishing emails. Training on more varied data raised detection of unseen phishing from 18% to about 65%. The two DistilBERT runs differ by 4 points, so it is not clearly better than the extended Logistic Regression, which is 335 times smaller, trains on a laptop and can explain its decisions; it is the recommended model. Full numbers: `results/extended_metrics.json`, `results/distilbert_metrics.json` and `results/distilbert_metrics_30k.json`.

## Local LLM comparison (Qwen 2.5 3B)

`llm_experiment.py` tests a free LLM that runs on the laptop, with no training on our data. It reruns the two analysis prompts from the report's Appendix A, then asks the model to label 100 emails (50 Nazario phishing, 50 CEAS legitimate, seed 42) as phishing or legitimate.

| Model | Accuracy | Precision | Recall | F1 | Time per email |
|---|---|---|---|---|---|
| Qwen 2.5 3B, zero-shot (100 emails) | 0.76 | 0.68 | 0.98 | 0.80 | 7.6 s (CPU) |

It catches almost all phishing but flags 23 of the 50 legitimate emails, often ordinary mailing-list posts with links; the extended Logistic Regression flags about 1% in milliseconds. A general LLM suits analyst second opinions, not filtering. The sample is small, so treat the numbers as indicative.

To rerun it, install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen2.5:3b
ollama serve                         # if Ollama is not already running
python llm_experiment.py qwen2.5:3b  # 15-20 minutes on a laptop CPU
```

Prompts, raw answers, the model digest and timings go to `results/llm_outputs_qwen25_3b.json`; scores go to `results/llm_metrics_qwen25_3b.json`.

## Saved models

The notebooks save their trained models so they can score new emails without retraining:

- `models/baseline_logreg_ceas.joblib`, `models/baseline_logreg_retrained.joblib`, `models/baseline_naive_bayes_ceas.joblib` (Section 11 of the main notebook)
- `models/extended_logistic_regression.joblib`, `models/extended_linear_svm.joblib`, `models/extended_naive_bayes.joblib`, `models/extended_gradient_boosting_features.joblib` (Section 8 of the extended notebook)

Load one with `joblib.load(path)` (same scikit-learn version as `requirements.txt`). The input columns are built by the notebook's feature code, as in its `check_email` function. The two DistilBERT models (`models/distilbert_phishing/`, trained on all six corpora, and `models/distilbert_phishing_no_nazario/`, the unseen-Nazario test model) are 268 MB each, too large for GitHub, so they are kept out of the repository; the Colab notebook saves them to Google Drive. Load one with `AutoModelForSequenceClassification.from_pretrained(path)` and `AutoTokenizer.from_pretrained(path)` (drop `token_type_ids` from the tokenizer output on transformers 4.x).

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

All files are in `data/` (gzip-compressed CSV, read directly by pandas). They come from the curated phishing email datasets of Champa, Rabbi and Zibran (2024), published on Zenodo (https://zenodo.org/records/8339691, CC BY 4.0) and also distributed on Kaggle as the *Phishing Email Dataset*.

| File | Rows | Use | Labels |
|---|---|---|---|
| `CEAS_08.csv.gz` | 39,154 | train / test | 21,842 malicious (1), 17,312 legitimate (0) |
| `Nazario.csv.gz` | 1,565 (1,563 after dropping 2 placeholder rows) | external test only | all phishing (1) |
| `Enron.csv.gz` | 29,767 | extended models | 13,976 malicious, 15,791 legitimate |
| `SpamAssasin.csv.gz` | 5,809 | extended models | 1,718 malicious, 4,091 legitimate |
| `Ling.csv.gz` | 2,859 | extended models | 458 malicious, 2,401 legitimate |
| `Nigerian_Fraud.csv.gz` | 3,332 | extended models | all fraud (1) |

Columns: `sender, receiver, date, subject, body, urls, label` (Enron and Ling have only `subject, body, label`).

SHA-256 of the uncompressed CSVs: CEAS_08 `22375e7d5f5a8229dbe987914ee9b3705656c590038662a7df6054629b376074`, Nazario `b8fbc4158fbdfaff1ed98584c43d72e283c6352d7ade4d457d34c1d79488d184`, Enron `11f28a5bdd3603f1829681ab6b55071b5f9af781b4e6694e39216b2996a96883`, SpamAssasin `3bfe8f8abff89f69a98456be50413c2fcb20a476141116dd84ee1507b980c00e`, Ling `9407c9e022accc6c831e54c5226b99b30ac4ae07682e63f5d483ed0ec17ff23c`, Nigerian_Fraud `f5d6930763cae6feeae6484131c79655a7440abbb97d6f51eab757aea4e6ab4b`.

## Repository layout

```
phishing_detection.ipynb   main analysis and baseline models
extended_model.ipynb       six corpora, harder features, four algorithms
distilbert_finetune.ipynb  fine-tuned DistilBERT (Colab GPU)
llm_experiment.py          local LLM comparison (Qwen 2.5 3B via Ollama)
data/                      datasets
figures/                   generated charts
results/                   generated metrics (JSON)
models/                    saved scikit-learn models (joblib)
requirements.txt
```

## AI use

An LLM (Claude) helped draft the threat hypotheses, indicator rules, code and text. Every indicator is validated against the data in the notebook, and every number comes from running the code. See the AI use and ethics statement at the end of the notebook. Qwen 2.5 3B (run locally with Ollama) was used only for the independent comparison above.
