#!/usr/bin/env python
# coding: utf-8

# # AI/ML-Based Phishing Email Threat Detection
# **IT113 Information Assurance and Security 2 — Final Term Project**
# 
# This notebook is the working system behind the project report. It:
# 
# 1. Loads a public, labeled email corpus and explains its structure and security relevance.
# 2. Runs a vulnerability and threat assessment: which attack patterns are present, and how strongly each one shows up in malicious versus legitimate mail.
# 3. Trains two text classifiers (TF-IDF + Logistic Regression, TF-IDF + Multinomial Naive Bayes).
# 4. Evaluates them with accuracy, precision, recall, F1, ROC-AUC and confusion matrices, plus an external test on real phishing emails from a different source and era.
# 5. Interprets the results in a security context and lists strengths and limitations.
# 
# Everything is seeded (`RANDOM_STATE = 42`), so re-running gives the same numbers. Figures are saved to `figures/` and the metrics to `results/metrics.json` for the report.

# ## 1. Setup

# In[1]:


import json, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import warnings
import matplotlib.pyplot as plt
from IPython.display import display

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay, classification_report)

RANDOM_STATE = 42
DATA = Path("data")
FIG = Path("figures"); FIG.mkdir(exist_ok=True)
RES = Path("results"); RES.mkdir(exist_ok=True)
pd.set_option("display.max_colwidth", 120)
# scikit-learn 1.10 warns that `C` will be renamed; `C` still works on every current version, so we keep it.
warnings.filterwarnings("ignore", category=FutureWarning)
plt.rcParams["figure.dpi"] = 110


# ## 2. Dataset
# 
# **Primary dataset: CEAS-2008** (`data/CEAS_08.csv.gz`), from the curated phishing email datasets released by Champa, Rabbi and Zibran (2024) and redistributed on Kaggle as the *Phishing Email Dataset*. It comes from the CEAS 2008 anti-spam challenge. Each row is one email with:
# 
# | column | meaning |
# |---|---|
# | `sender` | From header (display name and address) |
# | `receiver` | To header |
# | `date` | Date header |
# | `subject`, `body` | message text |
# | `urls` | 1 if the body contains a URL, else 0 |
# | `label` | 1 = malicious (spam/phishing), 0 = legitimate |
# 
# **External test set: Nazario phishing corpus** (`data/Nazario.csv.gz`), same curated release and same columns. It holds only phishing emails (label 1) collected by Jose Nazario (the copy used here is dated 2015 to 2022). It is never used for training. We use it to check whether the model catches real phishing from a different source and time period.
# 
# > Note on labels: CEAS-2008 "malicious" mail is mostly spam with phishing mixed in, and legitimate mail is largely technical mailing-list traffic. This matters for interpretation and is discussed in section 8.

# In[2]:


df = pd.read_csv(DATA / "CEAS_08.csv.gz")
naz = pd.read_csv(DATA / "Nazario.csv.gz")
print("CEAS-2008:", df.shape, "| Nazario:", naz.shape)
df.head(3)


# ## 3. Data exploration

# In[3]:


print(df.dtypes, "\n")
print("Missing values:\n", df.isna().sum(), "\n")
print("Duplicate (subject, body) pairs:", df.duplicated(["subject", "body"]).sum())

counts = df["label"].value_counts().rename({0: "legitimate", 1: "malicious"})
print("\nClass balance:\n", pd.concat([counts, (counts / len(df) * 100).round(1).rename("%")], axis=1))


# In[4]:


# Fill the few missing text fields so string operations never fail.
# Drop 2 mbox "folder internal data" placeholder rows that are not real emails.
naz = naz[~naz["subject"].fillna("").str.contains("FOLDER INTERNAL DATA")].reset_index(drop=True)
for d in (df, naz):
    d["subject"] = d["subject"].fillna("")
    d["receiver"] = d["receiver"].fillna("")
    d["body"] = d["body"].fillna("")

df["year"] = df["date"].str.extract(r"(\d{4})")[0]
print("Emails per year (top 5):\n", df["year"].value_counts().head())
naz["year"] = naz["date"].str.extract(r"(\d{4})")[0]
print("\nNazario years:", naz["year"].min(), "to", naz["year"].max())


# In[5]:


df["body_len"] = df["body"].str.len()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
counts.plot.bar(ax=axes[0], color=["#4C78A8", "#E45756"], rot=0)
axes[0].set_title("Class balance (CEAS-2008)"); axes[0].set_ylabel("emails")
for lab, name, c in [(0, "legitimate", "#4C78A8"), (1, "malicious", "#E45756")]:
    axes[1].hist(np.log10(df.loc[df.label == lab, "body_len"] + 1), bins=60, alpha=.6, label=name, color=c)
axes[1].set_title("Body length"); axes[1].set_xlabel("log10(characters)"); axes[1].legend()
plt.tight_layout(); plt.savefig(FIG / "eda_overview.png", bbox_inches="tight"); plt.show()
print(df.groupby("label")["body_len"].median().rename({0: "legitimate", 1: "malicious"}))


# In[6]:


print("Sample malicious subjects:")
print(df[df.label == 1]["subject"].sample(8, random_state=RANDOM_STATE).to_string(index=False))
print("\nSample legitimate subjects:")
print(df[df.label == 0]["subject"].sample(8, random_state=RANDOM_STATE).to_string(index=False))


# In[7]:


sender_domain = df["sender"].str.extract(r"@([\w.-]+)")[0].str.lower()
print("Top legitimate sender domains:\n", sender_domain[df.label == 0].value_counts().head(8))
print("\nTop malicious sender domains:\n", sender_domain[df.label == 1].value_counts().head(8))


# ## 4. Vulnerability and threat assessment
# 
# Email is the main entry point for social-engineering attacks. The weakness being exploited is mostly human (users trust what looks familiar and react to pressure), helped by technical gaps such as SMTP letting anyone write any `From` display name.
# 
# ### 4.1 Threat hypotheses (AI-assisted)
# We used an LLM (Claude) to draft a list of phishing and spam threat categories and the textual indicators an analyst would look for. Each one is a **hypothesis**: section 4.2 tests it against the data, so we only keep claims the data supports.
# 
# | ID | Threat | Indicators we look for | Security risk |
# |---|---|---|---|
# | T1 | Credential harvesting | "verify", "account", "password", "login", "suspended" | account takeover |
# | T2 | Urgency / pressure tactics | "urgent", "immediately", "expire", "act now", "limited time" | rushed, unchecked user action |
# | T3 | Financial fraud / advance-fee (419) | "bank", "transfer", "million", "beneficiary", "lottery", "winner" | direct money loss |
# | T4 | Malicious links | presence and number of URLs, raw IP addresses in links | malware download, fake login pages |
# | T5 | Sender spoofing / impersonation | display name contains a brand or another address that does not match the real sending domain | trust abuse, brand impersonation |
# | T6 | Scam and pharma spam | "viagra", "pills", "pharmacy", "replica", "free", "offer" | fraud, malware vector, productivity loss |
# | T7 | Obfuscation / shouting | high share of capital letters, many "!" | filter evasion, pressure |

# In[8]:


URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
IP_URL_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.I)

THREAT_TERMS = {
    "T1_credential": ["verify", "account", "password", "login", "log in", "suspend", "confirm your", "sign in"],
    "T2_urgency": ["urgent", "immediately", "expire", "act now", "limited time", "within 24 hours", "as soon as possible"],
    "T3_financial": ["bank", "transfer", "million", "beneficiary", "lottery", "winner", "western union", "inheritance"],
    "T6_scam_pharma": ["viagra", "cialis", "pills", "pharmacy", "replica", "watches", "free", "offer", "discount"],
}
BRANDS = ["paypal", "ebay", "amazon", "apple", "microsoft", "bank", "visa", "mastercard", "chase", "wells fargo", "irs"]

def term_hits(text, terms):
    t = text.lower()
    return sum(t.count(w) for w in terms)

def display_mismatch(sender):
    # T5: display name names a brand or an e-mail address that the real sending domain doesn't match.
    m = re.match(r'\s*"?([^"<]*)"?\s*<([^>]+)>', str(sender))
    if not m:
        return 0
    name, addr = m.group(1).lower(), m.group(2).lower()
    domain = addr.split("@")[-1]
    other = re.search(r"@([\w.-]+)", name)
    if other and other.group(1) != domain:
        return 1
    return int(any(b in name and b.replace(" ", "") not in domain for b in BRANDS))

def indicators(d):
    text = d["subject"] + " " + d["body"]
    out = pd.DataFrame(index=d.index)
    for k, terms in THREAT_TERMS.items():
        out[k] = text.map(lambda s, terms=terms: term_hits(s, terms))
    out["T4_url_count"] = d["body"].map(lambda s: len(URL_RE.findall(s)))
    out["T4_ip_url"] = d["body"].map(lambda s: int(bool(IP_URL_RE.search(s))))
    out["T5_display_mismatch"] = d["sender"].map(display_mismatch)
    letters = text.str.count(r"[A-Za-z]").clip(lower=1)
    out["T7_caps_ratio"] = text.str.count(r"[A-Z]") / letters
    out["T7_exclaims"] = text.str.count("!")
    out["log_body_len"] = np.log1p(d["body"].str.len())
    return out

t0 = time.time()
ind = indicators(df)
ind_naz = indicators(naz)
IND_COLS = list(ind.columns)
print(f"Indicators computed in {time.time() - t0:.1f}s:", IND_COLS)


# ### 4.2 Validating the hypotheses against the data
# For each indicator: the share of emails where it fires (value > 0) in legitimate mail, CEAS malicious mail and Nazario phishing, and the **lift** (how many times more common it is in malicious than legitimate mail). Lift well above 1 supports the hypothesis; near or below 1 means the indicator does not separate the classes in this data.

# In[9]:


flag = lambda X: (X > 0).mean() * 100
binary_cols = [c for c in IND_COLS if c not in ("T7_caps_ratio", "log_body_len")]
val = pd.DataFrame({
    "legit_%": flag(ind.loc[df.label == 0, binary_cols]),
    "malicious_%": flag(ind.loc[df.label == 1, binary_cols]),
    "nazario_phish_%": flag(ind_naz[binary_cols]),
})
val["lift_malicious_vs_legit"] = val["malicious_%"] / val["legit_%"].replace(0, np.nan)
val["lift_nazario_vs_legit"] = val["nazario_phish_%"] / val["legit_%"].replace(0, np.nan)
cont = pd.DataFrame({
    "legit_median": ind.loc[df.label == 0, ["T7_caps_ratio", "log_body_len"]].median(),
    "malicious_median": ind.loc[df.label == 1, ["T7_caps_ratio", "log_body_len"]].median(),
    "nazario_median": ind_naz[["T7_caps_ratio", "log_body_len"]].median(),
})
display(val.round(2)); display(cont.round(3))


# In[10]:


ax = val[["legit_%", "malicious_%", "nazario_phish_%"]].plot.barh(figsize=(9, 4.5), color=["#4C78A8", "#E45756", "#F58518"])
ax.set_xlabel("% of emails where the indicator fires"); ax.set_title("Threat indicators by class")
ax.invert_yaxis(); plt.tight_layout(); plt.savefig(FIG / "threat_indicators.png", bbox_inches="tight"); plt.show()


# In[11]:


# Cross-check with real samples: one Nazario phishing email that fires several indicators.
score = (ind_naz[binary_cols] > 0).sum(axis=1)
ex = naz.loc[score.idxmax()]
print("Indicators fired:", list(ind_naz.loc[score.idxmax(), binary_cols][lambda s: s > 0].index))
print("From:", ex["sender"]); print("Subject:", ex["subject"]); print(ex["body"][:600], "...")


# ### 4.3 What the assessment shows
# The data supports some hypotheses and contradicts others, and it shows that CEAS "malicious" mail and real phishing look different:
# 
# - **CEAS malicious mail is spam-shaped.** Scam/pharma vocabulary (T6, lift ≈ 1.6) and exclamation marks (T7, ≈ 1.5) are more common than in legitimate mail, and bodies are much shorter (median ≈ 280 vs ≈ 1,250 characters).
# - **Real phishing (Nazario) is credential- and pressure-shaped.** Credential terms (T1) fire in ≈ 71% of Nazario phishing vs ≈ 11% of legitimate mail (lift ≈ 6), urgency terms (T2) in ≈ 24% (lift ≈ 6), financial terms (T3) lift ≈ 3, and display-name spoofing (T5) fires in ≈ 10% of Nazario vs 0.4% of legitimate mail (lift ≈ 26).
# - **The same indicators are *rarer* in CEAS malicious mail than in legitimate mail** (T1 lift 0.14): technical mailing lists talk about accounts, passwords and logins all the time. A keyword rule like "flag emails that mention passwords" would block developers and miss spam.
# - **Link presence (T4) does not separate the CEAS classes** (≈ 68% in both) because mailing-list mail is full of links. Links to raw IP addresses are rare everywhere.
# - **Capital-letter ratio (T7)** is not higher in CEAS malicious mail, so that hypothesis is not supported here.
# 
# Security conclusion: the corpus contains several distinct threats, no single indicator is reliable, and a model trained only on CEAS-2008 is likely to learn "spam vs. mailing list" rather than "phishing vs. legitimate". We test exactly that risk in section 7.

# ## 5. Feature engineering and model design
# 
# **Text features:** subject and body are joined, URLs are replaced by a `urltoken` and e-mail addresses by `emailtoken` (so the model learns "has a link" rather than memorising one domain), then turned into TF-IDF vectors of words and two-word phrases (top 50,000 terms, seen in at least 2 emails, sublinear term frequency).
# 
# **Indicator features:** the 10 threat indicators from section 4 (scaled), added to the Logistic Regression model.
# 
# **Why these models**
# - *Logistic Regression*: a strong, fast baseline for sparse text; its coefficients show which words push an email towards "malicious", so analysts can audit it. It also accepts the mixed TF-IDF + indicator features.
# - *Multinomial Naive Bayes*: the classic spam-filter algorithm; very fast to train and works well with word counts, used here on TF-IDF text only (it needs non-negative inputs).
# 
# **Split:** stratified 80/20 train/test split with a fixed seed. The vectorizer and scaler are fitted inside a scikit-learn `Pipeline`, so they only ever see training data (no leakage into the test set).

# In[12]:


def clean(s):
    s = URL_RE.sub(" urltoken ", s)
    return re.sub(r"\S+@\S+", " emailtoken ", s)

X = pd.concat([ind, (df["subject"] + " " + df["body"]).map(clean).rename("text")], axis=1)
X_naz = pd.concat([ind_naz, (naz["subject"] + " " + naz["body"]).map(clean).rename("text")], axis=1)
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("train:", X_train.shape[0], "test:", X_test.shape[0],
      "| malicious share train/test: %.3f / %.3f" % (y_train.mean(), y_test.mean()))


# In[13]:


tfidf = lambda: TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2,
                                max_features=50_000, sublinear_tf=True, stop_words="english")

models = {
    "LogReg (TF-IDF + indicators)": Pipeline([
        ("features", ColumnTransformer([("text", tfidf(), "text"),
                                        ("ind", StandardScaler(), IND_COLS)])),
        ("clf", LogisticRegression(max_iter=2000, C=4.0)),
    ]),
    "Naive Bayes (TF-IDF)": Pipeline([
        ("features", ColumnTransformer([("text", tfidf(), "text")])),
        ("clf", MultinomialNB(alpha=0.1)),
    ]),
}

for name, m in models.items():
    t0 = time.time(); m.fit(X_train, y_train)
    print(f"{name}: trained in {time.time() - t0:.1f}s")


# ## 6. Evaluation
# 
# Metrics, with "malicious" as the positive class:
# - **Accuracy**: share of all emails classified correctly.
# - **Precision**: of the emails flagged malicious, how many really are. Low precision means legitimate mail gets quarantined (user friction, missed business mail).
# - **Recall**: of the malicious emails, how many we catch. Low recall means attacks reach the inbox, which is the costlier error in security.
# - **F1**: harmonic mean of precision and recall.
# - **ROC-AUC**: how well the model ranks malicious above legitimate across all thresholds (1.0 is perfect, 0.5 is random).

# In[14]:


def evaluate(m, X_, y_):
    p = m.predict(X_); s = m.predict_proba(X_)[:, 1]
    return {"accuracy": accuracy_score(y_, p), "precision": precision_score(y_, p),
            "recall": recall_score(y_, p), "f1": f1_score(y_, p), "roc_auc": roc_auc_score(y_, s)}

results = {name: evaluate(m, X_test, y_test) for name, m in models.items()}
res_df = pd.DataFrame(results).T.round(4)
res_df


# In[15]:


for name, m in models.items():
    print(f"=== {name} ===")
    print(classification_report(y_test, m.predict(X_test), target_names=["legitimate", "malicious"], digits=4))


# In[16]:


fig, axes = plt.subplots(1, 2, figsize=(10, 4))
cms = {}
for ax, (name, m) in zip(axes, models.items()):
    cm = confusion_matrix(y_test, m.predict(X_test)); cms[name] = cm.tolist()
    ConfusionMatrixDisplay(cm, display_labels=["legitimate", "malicious"]).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(name, fontsize=10)
plt.tight_layout(); plt.savefig(FIG / "confusion_matrices.png", bbox_inches="tight"); plt.show()
for name, cm in cms.items():
    (tn, fp), (fn, tp) = cm
    print(f"{name}: TN={tn} FP={fp} FN={fn} TP={tp}")


# In[17]:


fig, ax = plt.subplots(figsize=(5.5, 4.5))
for name, m in models.items():
    RocCurveDisplay.from_estimator(m, X_test, y_test, ax=ax, name=name)
ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set_title("ROC curves (test set)")
plt.tight_layout(); plt.savefig(FIG / "roc_curves.png", bbox_inches="tight"); plt.show()


# ### 6.1 Stability check: 5-fold cross-validation on the training set
# A single split can be lucky. Cross-validated F1 on the training data shows whether the result is stable.

# In[18]:


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = {}
for name, m in models.items():
    s = cross_val_score(m, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
    cv_scores[name] = {"f1_mean": s.mean(), "f1_std": s.std()}
    print(f"{name}: F1 = {s.mean():.4f} ± {s.std():.4f}")


# ## 7. External test: real phishing from another source (Nazario, 2015–2022)
# All Nazario emails are phishing, so the only meaningful metric is **recall (detection rate)**: the share we flag as malicious. This tests generalisation to a different source and to newer phishing than the 2008 training data.

# In[19]:


naz_recall = {}
for name, m in models.items():
    p = m.predict(X_naz); naz_recall[name] = p.mean()
    print(f"{name}: detected {p.sum()} / {len(p)} phishing emails = {p.mean():.2%}")

best = max(naz_recall, key=naz_recall.get)
by_year = pd.Series(models[best].predict(X_naz), index=naz.index).groupby(naz["year"]).agg(["mean", "size"])
by_year = by_year[by_year["size"] >= 20]
ax = by_year["mean"].mul(100).plot.bar(figsize=(9, 3.4), color="#F58518", rot=45)
ax.set_ylabel("detection rate (%)"); ax.set_ylim(0, 100); ax.set_title(f"Nazario phishing detected by year — {best}")
plt.tight_layout(); plt.savefig(FIG / "nazario_by_year.png", bbox_inches="tight"); plt.show()
by_year.round(3).T


# ### 7.1 Mitigation experiment: retrain with real phishing examples
# The low Nazario detection rate is a **model vulnerability**: attackers whose lures look like modern credential phishing get through. The standard fix is to retrain with recent, representative phishing. We add a random half of Nazario to the training data, keep the other half as an unseen test, and compare both models on the same held-out half and on the original CEAS test set.
# 
# Caveat: all Nazario emails come from one collection, so part of the gain may come from source-specific style. It still shows the direction a real deployment should take: keep feeding newly reported phishing back into training.

# In[20]:


naz_train_idx, naz_test_idx = train_test_split(X_naz.index, test_size=0.5, random_state=RANDOM_STATE)
X_aug = pd.concat([X_train, X_naz.loc[naz_train_idx]])
y_aug = np.concatenate([y_train, np.ones(len(naz_train_idx), dtype=int)])

retrained = Pipeline([
    ("features", ColumnTransformer([("text", tfidf(), "text"), ("ind", StandardScaler(), IND_COLS)])),
    ("clf", LogisticRegression(max_iter=2000, C=4.0)),
]).fit(X_aug, y_aug)

base = models["LogReg (TF-IDF + indicators)"]
mitigation = {}
for label, m in [("LogReg trained on CEAS only", base), ("LogReg retrained with Nazario half", retrained)]:
    r = evaluate(m, X_test, y_test)
    r["nazario_heldout_recall"] = m.predict(X_naz.loc[naz_test_idx]).mean()
    mitigation[label] = r
mit_df = pd.DataFrame(mitigation).T.round(4)
display(mit_df)
ax = mit_df[["precision", "recall", "nazario_heldout_recall"]].T.plot.bar(figsize=(7, 3.6), rot=0, color=["#9D9D9D", "#54A24B"])
ax.set_ylim(0, 1.05); ax.set_title("Effect of retraining with real phishing"); ax.legend(loc="lower left", fontsize=8)
plt.tight_layout(); plt.savefig(FIG / "mitigation_retrain.png", bbox_inches="tight"); plt.show()


# ## 8. Interpretation
# ### 8.1 What the model learned
# The largest Logistic Regression coefficients show the words and indicators that push a prediction towards malicious or legitimate. Analysts can sanity-check them: a model leaning on meaningless tokens would be a red flag.

# In[21]:


lr = models["LogReg (TF-IDF + indicators)"]
names = lr.named_steps["features"].get_feature_names_out()
coef = lr.named_steps["clf"].coef_[0]
order = np.argsort(coef)
top = pd.DataFrame({
    "most_legitimate": [names[i].split("__", 1)[1] for i in order[:20]],
    "most_malicious": [names[i].split("__", 1)[1] for i in order[::-1][:20]],
})
display(top)
ind_coef = pd.Series(coef[[i for i, n in enumerate(names) if n.startswith("ind__")]], index=IND_COLS).sort_values()
print("Indicator coefficients (positive = pushes towards malicious):\n", ind_coef.round(3))


# ### 8.2 Error analysis
# False negatives are attacks that would reach the inbox; false positives are legitimate emails that would be blocked. Reading a few shows what the model struggles with.

# In[22]:


pred = lr.predict(X_test)
test_rows = df.loc[X_test.index]
fn = test_rows[(y_test == 1) & (pred == 0)]
fp = test_rows[(y_test == 0) & (pred == 1)]
print(f"False negatives: {len(fn)} | False positives: {len(fp)}\n")
print("--- Missed malicious (subject | start of body) ---")
for _, r in fn.head(5).iterrows():
    print("*", r["subject"][:80], "|", r["body"][:150].replace("\n", " "))
print("\n--- Legitimate flagged as malicious ---")
for _, r in fp.head(5).iterrows():
    print("*", r["subject"][:80], "|", r["body"][:150].replace("\n", " "))

missed_naz = naz[lr.predict(X_naz) == 0]
print(f"\n--- Nazario phishing the model missed ({len(missed_naz)}), sample subjects ---")
print(missed_naz["subject"].sample(min(8, len(missed_naz)), random_state=RANDOM_STATE).to_string(index=False))


# ### 8.3 Strengths
# - **Very high accuracy on in-distribution mail** (Logistic Regression: accuracy ≈ 99.6%, F1 ≈ 99.6%, only 10 missed malicious emails out of 4,369 in the test set) with simple, fast, cheap models (training takes seconds on a laptop; no GPU).
# - **Explainable**: Logistic Regression weights and the threat-indicator table let an analyst see *why* an email was flagged, which supports triage and audit.
# - **Reproducible**: public data, fixed seed, leakage-safe pipeline, cross-validation to confirm stability.
# - **Tested beyond the training source**: the Nazario test exposed a weakness that the benchmark score hides, and the retraining experiment shows how to fix it.
# 
# ### 8.4 Limitations
# - **Label and topic bias**: CEAS-2008 malicious mail is mostly spam, and legitimate mail is mostly technical mailing lists. The top model words confirm it ("wrote", "python", "opensuse", "patch" mean legitimate; "replica", "watches", "love", "cnn" mean malicious). The ≈ 99.6% test accuracy therefore measures "spam vs. mailing list" and overstates how well the model would separate phishing from ordinary business email.
# - **Poor transfer to real, modern phishing**: the CEAS-only models catch almost all CEAS malicious mail but only about 1 in 5 Nazario phishing emails (Logistic Regression) and almost none with Naive Bayes. Typical misses are short "account security / mailbox quota / confirm ownership" lures, which look nothing like 2008 spam. Retraining with real phishing (section 7.1) closes most of that gap.
# - **Concept drift**: training data is from 2008 while the phishing test set is from 2015–2022; attacker language changes over time, so the model must be retrained regularly.
# - **Text only**: no email headers (SPF/DKIM/DMARC results, routing), no attachment analysis, no URL reputation or landing-page checks.
# - **Evasion**: attackers can avoid trigger words, use images instead of text, or write fluent LLM-generated lures. Bag-of-words models are easy to probe and evade.
# - **Simple heuristics**: the spoofing and keyword indicators are deliberately basic and miss many real cases (low firing rate for T5).
# - **English only**, and false positives still block some legitimate mail, so a human review path is needed.
# 
# ### 8.5 Real-world applicability
# After retraining on current, organisation-specific phishing (including user-reported emails), this is suitable as **one scoring layer** in an email security gateway: score each inbound message, quarantine high scores, add a warning banner for medium scores, and send user-reported emails back as new training data. It should sit beside, not replace, authentication checks (SPF/DKIM/DMARC), URL sandboxing and user awareness training. Mitigation recommendations based on these findings are in the report.

# ## 9. Save results for the report

# In[23]:


summary = {
    "dataset": {"name": "CEAS-2008 (Champa et al. 2024 curated phishing datasets)", "n_emails": int(len(df)),
                "n_malicious": int((df.label == 1).sum()), "n_legitimate": int((df.label == 0).sum()),
                "train_size": int(len(X_train)), "test_size": int(len(X_test))},
    "external_test": {"name": "Nazario phishing corpus", "n_emails": int(len(naz))},
    "test_metrics": res_df.to_dict(orient="index"),
    "confusion_matrices": cms,
    "cv_f1_train_5fold": cv_scores,
    "nazario_recall": naz_recall,
    "mitigation_retrain": mit_df.to_dict(orient="index"),
}
(RES / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))
print(json.dumps(summary, indent=2, default=float))


# ## 10. Try it: check any email
# Paste an email's sender, subject and body into `check_email` to see what the models decide. It runs the same cleaning and indicator code as training, then scores the email with the CEAS-only model and the model retrained with real phishing (Section 7.1). A score is the model's probability that the email is malicious; 0.5 or more means it is flagged.
# 
# The examples below are new, hand-written emails that are not in either dataset. The last one is a legitimate class announcement that the models wrongly flag, which shows the topic bias from Section 7: plain, non-technical mail looks unusual to a model whose legitimate training mail is mostly mailing lists.

# In[24]:


def check_email(sender, subject, body):
    d = pd.DataFrame([{"sender": sender, "subject": subject, "body": body}])
    X_new = pd.concat([indicators(d), (d["subject"] + " " + d["body"]).map(clean).rename("text")], axis=1)
    for name, m in [("CEAS-only LogReg", models["LogReg (TF-IDF + indicators)"]),
                    ("Retrained LogReg", retrained)]:
        p = m.predict_proba(X_new)[0, 1]
        print(f"{name:17s} {p:.3f}  ->  {'PHISHING / MALICIOUS' if p >= 0.5 else 'legitimate'}")
    fired = [k for k, v in indicators(d).iloc[0].items() if k not in ("T7_caps_ratio", "log_body_len") and v > 0]
    print("Indicators fired:", ", ".join(fired) or "none")

examples = [
    ("PayPal Security <security@paypa1-alerts.com>", "Your account has been suspended",
     "Dear customer, we detected unusual activity. Verify your password immediately at "
     "http://paypa1-verify.com/login or your account will be closed within 24 hours."),
    ("Accounts Payable <ap@vendor-invoices.biz>", "Overdue invoice - wire transfer required",
     "Hello, please process the attached invoice today. Wire transfer the payment to our new bank account urgently."),
    ("Maria Santos <maria.santos@gmail.com>", "Notes from Tuesday's meeting",
     "Hi team, attached are the notes from our project meeting. Let's finalize the slides by Friday. Thanks!"),
    ("Prof. Reyes <reyes@university.edu.ph>", "IT113 final project schedule",
     "Good day class, the final project defense will be on December 16. Please submit your report before then."),
]
for sender, subject, body in examples:
    print(f"\n--- {subject}")
    check_email(sender, subject, body)

# Try your own:
# check_email("Name <someone@example.com>", "Subject here", "Body text here")


# ## 11. Save the trained models
# The trained pipelines (vectorizer, scaler and classifier together) are saved with `joblib`, so they can score new emails later without retraining. Loading needs the same scikit-learn version (see `requirements.txt`) and the `clean` and `indicators` functions above to build the input columns.

# In[25]:


import joblib
MODELS = Path("models"); MODELS.mkdir(exist_ok=True)
joblib.dump(models["LogReg (TF-IDF + indicators)"], MODELS / "baseline_logreg_ceas.joblib", compress=3)
joblib.dump(retrained, MODELS / "baseline_logreg_retrained.joblib", compress=3)
for f in sorted(MODELS.glob("baseline_*.joblib")):
    print(f"saved {f}  ({f.stat().st_size / 1e6:.1f} MB)")

# Check: a reloaded model gives exactly the same answers as the one in memory.
reloaded = joblib.load(MODELS / "baseline_logreg_retrained.joblib")
assert (reloaded.predict_proba(X_test) == retrained.predict_proba(X_test)).all()
print("reloaded model matches; to use it elsewhere:  model = joblib.load('models/baseline_logreg_retrained.joblib')")


# ## AI use and ethics statement
# - **AI assistance:** An LLM (Claude, by Anthropic) helped draft the threat hypotheses in section 4.1, the indicator rules and parts of this notebook's code and text. Every AI-suggested indicator was tested against the data in section 4.2 before being used, and all numbers in this notebook are produced by the code, not by the AI.
# - **Data:** Both datasets are public research corpora. They contain real email addresses and message text; we use them only for research, do not attempt to contact anyone in them, and do not republish individual emails beyond short excerpts for analysis.
# - **Responsible use:** The model and indicator list are for defence. A phishing classifier can also be used by attackers to test lures against it, which is one reason a deployed filter should be combined with other controls and retrained regularly.
# 
# ## References
# - Champa, A. I., Rabbi, M. F., & Zibran, M. F. (2024). *Curated Datasets and Feature Analysis for Phishing Email Detection with Machine Learning.* IEEE 3rd International Conference on Computing and Machine Intelligence (ICMI).
# - CEAS 2008 Live Spam Challenge corpus.
# - Nazario, J. Phishing corpus (monkey.org/~jose/phishing).
# - Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
