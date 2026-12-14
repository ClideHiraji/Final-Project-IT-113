"""Run the Appendix A prompts and a zero-shot email classification test on a local LLM.

Needs Ollama running (`ollama serve`) with the model pulled (`ollama pull qwen2.5:7b`).
Usage: python llm_experiment.py [model], e.g. qwen2.5:3b. Writes every prompt, raw answer,
model digest and timing to results/llm_outputs_<model>.json and the scores to results/llm_metrics_<model>.json.
"""
import json, sys, time, urllib.request
from datetime import datetime, timezone

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:7b"
TAG = MODEL.replace(":", "_").replace(".", "")
URL = "http://127.0.0.1:11434"
SEED = 42
N_PER_CLASS = 50
MAX_CHARS = 1500  # body characters sent per email, keeps CPU time reasonable

# The random sample printed by phishing_detection.ipynb, Section 2 (seed 42)
MALICIOUS_SUBJECTS = [
    "The bigger tool", "CNN.com Daily Top 10", "Satisfy your woman?s craving easily", "Great power",
    "Male Enhancement Reviews", "CNN Alerts: My Custom Alert", "Finally your new healthy life. 85",
    "Get your doctor provided paperwork refilled online and have it sent to your door step",
]
LEGIT_SUBJECTS = [
    "[SM-DEVEL] SubFolders untranslated", "[Python-3000] PEP 3102 question",
    "[Perl Jobs] Small order processing job (telecommute), United States, WA, Spokane",
    "Re: [Python-3000] Code freeze?", "Re: [ILUG] linux laptop: T61p or Macbook Pro",
    "[UAI] [FOMI]: Call for Participation",
    "[ spambayes-Bugs-1387699 ] train_on_filter=True needs the db to be opened read/write",
    "Re: [Python-3000] [Python-Dev] Invitation to try out open source code review tool",
]


def chat(prompt, fmt=None, num_predict=700):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": False,
            "options": {"temperature": 0, "seed": SEED, "num_predict": num_predict, "num_ctx": 4096}}
    if fmt:
        body["format"] = fmt
    req = urllib.request.Request(URL + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        out = json.load(r)
    return out["message"]["content"], round(time.time() - t, 1)


def load(name):
    d = pd.read_csv(f"data/{name}.csv.gz")
    d["subject"] = d["subject"].fillna("").astype(str)
    d["body"] = d["body"].fillna("").astype(str)
    d = d[(d.subject.str.strip() + d.body.str.strip()) != ""]
    return d.drop_duplicates(subset=["subject", "body"])


def main():
    tags = json.load(urllib.request.urlopen(URL + "/api/tags"))
    digest = next(m["digest"] for m in tags["models"] if m["name"] == MODEL)
    log = {"model": MODEL, "digest": digest, "run_at": datetime.now(timezone.utc).isoformat(), "prompts": []}

    # Experiment 1: the two Appendix A prompts
    naz = load("Nazario")
    hsbc = naz[naz.sender.astype(str).str.contains("angel-kai.net", na=False)].iloc[0]
    p1 = ("Here are 8 subject lines labeled malicious and 8 labeled legitimate, a random sample from the "
          "CEAS-2008 dataset (seed 42). List the persuasion techniques, link tricks and sender anomalies you see, "
          "and propose measurable features for each that we can compute from the email text and sender field.\n\n"
          "Malicious:\n" + "\n".join(f"- {s}" for s in MALICIOUS_SUBJECTS) +
          "\n\nLegitimate:\n" + "\n".join(f"- {s}" for s in LEGIT_SUBJECTS))
    p2 = ("Here is one email from the Nazario phishing corpus. Which phishing techniques does it use, and which of "
          "these indicators should fire: credential terms, urgency terms, financial terms, spam/pharma terms, "
          "URL count, IP-address link, display-name vs sender-domain mismatch, capital-letter ratio, exclamation marks?\n\n"
          f"From: {hsbc.sender}\nSubject: {hsbc.subject}\n\n{hsbc.body[:MAX_CHARS]}")
    for name, p in [("prompt1_indicator_discovery", p1), ("prompt2_worked_example", p2)]:
        ans, secs = chat(p)
        log["prompts"].append({"name": name, "prompt": p, "answer": ans, "seconds": secs})
        print(f"{name}: {secs}s")

    # Experiment 2: zero-shot classification of 50 phishing + 50 legitimate emails
    ceas = load("CEAS_08")
    sample = pd.concat([naz.sample(N_PER_CLASS, random_state=SEED).assign(y=1),
                        ceas[ceas.label == 0].sample(N_PER_CLASS, random_state=SEED).assign(y=0)])
    schema = {"type": "object", "properties": {"label": {"type": "string", "enum": ["phishing", "legitimate"]},
                                               "reason": {"type": "string"}}, "required": ["label", "reason"]}
    preds, rows = [], []
    for i, r in enumerate(sample.itertuples()):
        p = ("You are an email security analyst. Classify this email as phishing (any malicious, fraudulent or "
             "credential-stealing email) or legitimate. Answer in JSON with a label and a one-sentence reason.\n\n"
             f"From: {r.sender}\nSubject: {r.subject}\n\n{r.body[:MAX_CHARS]}")
        ans, secs = chat(p, fmt=schema, num_predict=120)
        try:
            label = json.loads(ans)["label"]
        except (ValueError, KeyError):
            label = "unparsed"
        pred = 1 if label == "phishing" else 0  # unparsed counts as a miss
        preds.append(pred)
        rows.append({"source": "Nazario" if r.y else "CEAS_08 legit", "subject": r.subject[:120],
                     "true": int(r.y), "pred": pred, "label": label, "answer": ans, "seconds": secs})
        print(f"{i + 1}/{len(sample)} true={r.y} pred={pred} {secs}s", flush=True)
    log["classification"] = rows
    y = sample.y.tolist()
    metrics = {"model": MODEL, "digest": digest, "n": len(y), "n_phishing": N_PER_CLASS, "n_legitimate": N_PER_CLASS,
               "accuracy": round(accuracy_score(y, preds), 4), "precision": round(precision_score(y, preds, zero_division=0), 4),
               "recall": round(recall_score(y, preds), 4), "f1": round(f1_score(y, preds), 4),
               "confusion_matrix": confusion_matrix(y, preds).tolist(),
               "unparsed": sum(r["label"] == "unparsed" for r in rows),
               "mean_seconds_per_email": round(sum(r["seconds"] for r in rows) / len(rows), 1)}
    json.dump(log, open(f"results/llm_outputs_{TAG}.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    json.dump(metrics, open(f"results/llm_metrics_{TAG}.json", "w"), indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
