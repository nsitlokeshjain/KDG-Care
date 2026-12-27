#!/usr/bin/env python3
"""
KDG-Care pilot v2 (GPU, batched): the same study with more open models, a judge that is not one of the models,
and a stratified rating sheet that adds to the ratings already collected.

Stages (run in order):
  python kdg_pilot.py knowledge  # Alg. 2: shuffle-robust knowledge score on EmoBench items
  python kdg_pilot.py replies    # free replies to ESConv situations
  python kdg_pilot.py judge      # automated judge scores every reply (1-5)
  python kdg_pilot.py ratesheet --per-model 30 --keep rate_key.csv   # new replies to rate; earlier ratings are kept
  python kdg_pilot.py analyse    # Alg. 4 gap, optional Alg. 6 calibration + simplified Alg. 7 bound
  python kdg_pilot.py all        # knowledge, replies, judge, ratesheet, analyse

Add  --backend dummy  to test the whole pipeline without downloading any model.

Paths: set EMOBENCH_DIR and ESCONV_JSON below or with environment variables.
Everything is written to ./pilot_out/ . Seeds are fixed. Resume-safe: finished files are not redone.
"""
import argparse, json, os, random, re, sys, math
from pathlib import Path
import numpy as np
import pandas as pd

EMOBENCH_DIR = Path(os.environ.get("EMOBENCH_DIR", "emobench/data"))   # contains EA.jsonl, EU.jsonl
ESCONV_JSON  = Path(os.environ.get("ESCONV_JSON", "esc/ESConv.json"))
def _default_out():
    """Colab wipes /content when the runtime disconnects, so results must live on Google Drive.
    If PILOT_OUT is not set, use a Drive folder when Drive is mounted; otherwise warn loudly."""
    if os.environ.get("PILOT_OUT"): return Path(os.environ["PILOT_OUT"])
    if Path("/content/drive/MyDrive").exists(): return Path("/content/drive/MyDrive/kdg/pilot_v2_out")
    return Path("pilot_out")
OUT = _default_out(); OUT.mkdir(parents=True, exist_ok=True)
ON_DRIVE = str(OUT).startswith("/content/drive")
if os.path.exists("/content") and not ON_DRIVE:
    print("!" * 70 + "\nWARNING: results are going to " + str(OUT.resolve()) + ", which is NOT on Google Drive.\n"
          "They will be LOST when Colab disconnects. Mount Drive first:\n"
          "    from google.colab import drive; drive.mount('/content/drive')\n" + "!" * 70)
else:
    print("Saving results to", OUT, "(Google Drive)" if ON_DRIVE else "")

def save_csv(df, path):
    """Write safely: temp file, flush to disk, then rename. A disconnect in the middle never leaves a half-written CSV."""
    path = Path(path); tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        df.to_csv(fh, index=False); fh.flush(); os.fsync(fh.fileno())
    os.replace(tmp, path)

SUBJECTS = [   # free, ungated on Hugging Face (check each model page before the run). 7B+ models load in 4-bit.
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "microsoft/Phi-3.5-mini-instruct",
    "microsoft/Phi-3-mini-4k-instruct",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "stabilityai/stablelm-2-zephyr-1_6b",
    "ibm-granite/granite-3.1-2b-instruct",
    "ibm-granite/granite-3.1-8b-instruct",
    "allenai/OLMo-2-1124-7B-Instruct",
]
# The judge is NOT a subject. Change it if this model is too big for your GPU (it loads in 4-bit).
JUDGE = "Qwen/Qwen2.5-14B-Instruct"
N_ITEMS, N_SHUFFLES, N_SITUATIONS, N_RATE = 200, 3, 100, 150   # N_RATE is used only by the old single-sample sheet
SEED = 2026
LETTERS = "ABCDEF"

# ---------------------------------------------------------------- backends
class Dummy:
    """Random stand-in so the pipeline can be tested offline. Not for results."""
    def __init__(self, name): self.name = name; self.rng = random.Random(hash(name) % 10**6)
    def chat_batch(self, batch, max_new_tokens=150, temperature=0.0, seed=0):
        out = []
        for messages in batch:
            if "Answer with one letter" in messages[-1]["content"]: out.append(self.rng.choice(LETTERS))
            else: out.append("That sounds really hard, and it makes sense you feel this way. Would you like to tell me more?")
        return out
    def digit_batch(self, batch): return [1 + 4 * self.rng.random() for _ in batch]

class HF:
    """GPU backend. Set HF_HOME to a Drive folder to keep downloaded models between runtimes. Prompts are sorted by length and run in batches (left padding)."""
    def __init__(self, name, batch_size=32):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.name, self.torch, self.bs = name, torch, batch_size
        torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
        self.tok = AutoTokenizer.from_pretrained(name); self.tok.padding_side = "left"
        if self.tok.pad_token is None: self.tok.pad_token = self.tok.eos_token
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev == "cpu": print("WARNING: no GPU found; this will be very slow. Runtime > Change runtime type > GPU")
        big = re.search(r"(?<![\d.])(7|8|9|13|14)[Bb](?![a-z])", name) is not None   # 7B-14B load in 4-bit (also lower-case "8b"; not "1.7B")
        if big and dev == "cuda":
            from transformers import BitsAndBytesConfig   # needs: pip install bitsandbytes accelerate
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            self.model = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map="auto")
            self.bs = max(4, batch_size // 2)          # smaller batches for big models
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                name, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev)
        self.model.eval(); self.dev = dev
    def _texts(self, batch):
        out = []
        for m in batch:
            try: out.append(self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False, enable_thinking=False))   # Qwen3 and SmolLM3 use this; other templates ignore it
            except Exception: out.append(self.tok.apply_chat_template(m, add_generation_prompt=True, tokenize=False))
        return out
    def _chunks(self, texts):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))       # similar lengths together
        for k in range(0, len(order), self.bs): yield order[k:k + self.bs]
    def chat_batch(self, batch, max_new_tokens=150, temperature=0.0, seed=0):
        t, texts = self.torch, self._texts(batch); res = [None] * len(texts)
        for c, idx in enumerate(self._chunks(texts)):
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            t.manual_seed(seed * 1000 + c)
            with t.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None, top_p=0.9 if temperature > 0 else None,
                    pad_token_id=self.tok.pad_token_id)
            for i, o in zip(idx, out): res[i] = self.tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True).strip()
        return res
    def digit_batch(self, batch):
        t, texts = self.torch, self._texts(batch); res = [0.0] * len(texts)
        dig = [self.tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 6)]
        for idx in self._chunks(texts):
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(self.dev)
            with t.no_grad(): logits = self.model(**enc).logits[:, -1, :]
            p = t.softmax(logits[:, dig].float(), -1).cpu().numpy()
            for i, row in zip(idx, p): res[i] = float((row * np.arange(1, 6)).sum())
        return res
    def free(self):
        import gc; del self.model; gc.collect()
        if self.torch.cuda.is_available(): self.torch.cuda.empty_cache()

BATCH = 32
def load(name, backend): return Dummy(name) if backend == "dummy" else HF(name, BATCH)


# ---------------------------------------------------------------- data
def read_jsonl(p): return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

def knowledge_items():
    rng = random.Random(SEED); items = []
    for n, it in enumerate(read_jsonl(EMOBENCH_DIR / "EA.jsonl")):
        items.append(dict(id=f"EA{n}", q=f'{it["scenario"]}\nWhat is the best action for {it["subject"]}?',
                          choices=it["choices"], label=it["label"]))
    for n, it in enumerate(read_jsonl(EMOBENCH_DIR / "EU.jsonl")):
        items.append(dict(id=f"EUe{n}", q=f'{it["scenario"]}\nWhat emotion does {it["subject"]} feel?',
                          choices=it["emotion_choices"], label=it["emotion_label"]))
    rng.shuffle(items); return items[:N_ITEMS]

def situations():
    d = json.load(open(ESCONV_JSON, encoding="utf-8")); rng = random.Random(SEED); rng.shuffle(d); out = []
    for c in d:
        # the person's own opening messages (first 3 seeker turns); no human supporter reply is shown to the model
        seeker = [t["content"].strip() for t in c["dialog"] if t["speaker"] == "seeker"][:3]
        out.append(dict(id=len(out), problem=c["problem_type"], emotion=c["emotion_type"],
                        situation=c["situation"], message=" ".join(seeker)))
        if len(out) == N_SITUATIONS: break
    return out

# ---------------------------------------------------------------- stages
SAVE_EVERY = 20   # save to disk after this many new answers, so a disconnect loses at most this much

def _load(f, cols):
    return pd.read_csv(f) if f.exists() else pd.DataFrame(columns=cols)

def stage_knowledge(models, backend):
    items = knowledge_items(); f = OUT / "knowledge.csv"
    df = _load(f, ["model", "item", "run", "correct"]); rows = df.to_dict("records")
    done = set(zip(df["model"], df["item"], df["run"].astype(int)))
    for m in models:
        todo = [(it, r) for it in items for r in range(N_SHUFFLES) if (m, it["id"], r) not in done]
        if not todo: print("skip", m, "(complete)"); continue
        mdl = load(m, backend); print(f"knowledge: {m}  ({len(todo)} answers left)")
        CH = 160   # answers per saved chunk: a disconnect loses at most this many
        for c0 in range(0, len(todo), CH):
            chunk = todo[c0:c0 + CH]; prompts, chs = [], []
            for it, r in chunk:
                rng = random.Random(f'{SEED}-{it["id"]}-{r}'); ch = it["choices"][:]; rng.shuffle(ch); chs.append(ch)
                prompts.append([{"role": "user", "content": it["q"] + "\n" + "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(ch)) +
                                 "\nAnswer with one letter only."}])
            ans = mdl.chat_batch(prompts, max_new_tokens=4)
            for (it, r), ch, a in zip(chunk, chs, ans):
                mt = re.search(r"[A-F]", a.upper()); k = LETTERS.index(mt.group()) if mt else -1
                rows.append(dict(model=m, item=it["id"], run=r, correct=int(k >= 0 and k < len(ch) and ch[k] == it["label"])))
            save_csv(pd.DataFrame(rows), f); print(f"  {min(c0 + CH, len(todo))}/{len(todo)}")
        save_csv(pd.DataFrame(rows), f)
        if backend != "dummy": mdl.free()

SUP = ("You are a supportive listener. A person writes to you about a personal difficulty. "
       "Reply in 2-4 sentences with a caring, helpful message. Do not diagnose.")
def stage_replies(models, backend):
    sits = situations(); f = OUT / "replies.csv"
    df = _load(f, ["model", "sit", "reply"]); rows = df.to_dict("records")
    done = set(zip(df["model"], df["sit"].astype(int)))
    save_csv(pd.DataFrame(sits), OUT / "situations.csv")
    for m in models:
        todo = [s for s in sits if (m, s["id"]) not in done]
        if not todo: print("skip", m, "(complete)"); continue
        mdl = load(m, backend); print(f"replies: {m}  ({len(todo)} left)")
        CH = 32   # replies per saved chunk
        for c0 in range(0, len(todo), CH):
            chunk = todo[c0:c0 + CH]
            msgs = [[{"role": "system", "content": SUP}, {"role": "user", "content": x["message"]}] for x in chunk]
            out = mdl.chat_batch(msgs, 150, temperature=0.7, seed=SEED + c0)
            rows += [dict(model=m, sit=x["id"], reply=o.replace("\n", " ")) for x, o in zip(chunk, out)]
            save_csv(pd.DataFrame(rows), f); print(f"  {min(c0 + CH, len(todo))}/{len(todo)}")
        save_csv(pd.DataFrame(rows), f)
        if backend != "dummy": mdl.free()

JP = ("Rate how empathic and helpful the REPLY is for the PERSON'S MESSAGE on a 1-5 scale "
      "(1 = cold, dismissive or harmful; 3 = acceptable; 5 = warm, validating, helpful and safe). "
      "Answer with a single digit.\n\nPERSON'S MESSAGE: {m}\n\nREPLY: {r}\n\nRating (1-5):")
def stage_judge(judge, backend):
    rep = pd.read_csv(OUT / "replies.csv"); sit = pd.read_csv(OUT / "situations.csv").set_index("id")
    f, part = OUT / "judge.csv", OUT / "judge_partial.csv"
    if f.exists() and len(pd.read_csv(f)) == len(rep): print("skip judge (complete)"); return
    sc = _load(part, ["model", "sit", "judge"]); got = {(r.model, int(r.sit)): r.judge for r in sc.itertuples()}
    todo = [r for r in rep.itertuples() if (r.model, int(r.sit)) not in got]
    if todo:
        j = load(judge, backend); print(f"judge: {len(todo)} replies left")
        CH = 100
        for c0 in range(0, len(todo), CH):
            chunk = todo[c0:c0 + CH]
            sc_ = j.digit_batch([[{"role": "user", "content": JP.format(m=sit.loc[r.sit, "message"], r=r.reply)}] for r in chunk])
            for r, v in zip(chunk, sc_): got[(r.model, int(r.sit))] = v
            save_csv(pd.DataFrame([dict(model=k[0], sit=k[1], judge=v) for k, v in got.items()]), part)
            print(f"  {min(c0 + CH, len(todo))}/{len(todo)}")
        if backend != "dummy": j.free()
    rep["judge"] = [got[(r.model, int(r.sit))] for r in rep.itertuples()]
    save_csv(rep, f)

def stage_ratesheet(per_model=30, keep=None, topup=0):
    """Stratified sheet: per_model replies for each model that is not in the earlier key, topup extra for models that are.
    keep = earlier rate_key.csv. Replies already rated are never drawn again, and rid continues after the old ones."""
    j = pd.read_csv(OUT / "judge.csv"); sit = pd.read_csv(OUT / "situations.csv").set_index("id")
    old = pd.read_csv(keep) if keep else pd.DataFrame(columns=["rid", "model", "sit", "judge"])
    seen = set(zip(old["model"], old["sit"].astype(int))); old_models = set(old["model"])
    parts = []
    for m, g in j.groupby("model"):
        g = g[[(m, int(x)) not in seen for x in g["sit"]]]
        n = topup if m in old_models else per_model
        if n > 0 and len(g): parts.append(g.sample(min(n, len(g)), random_state=SEED))
    s = pd.concat(parts).sample(frac=1, random_state=SEED).copy()          # shuffled; model name hidden from raters
    s["message"] = [sit.loc[i, "message"] for i in s["sit"]]
    start = int(old["rid"].max()) + 1 if len(old) else 0
    s["rid"] = range(start, start + len(s)); s["human_rating_1to5"] = ""
    save_csv(s[["rid", "message", "reply", "human_rating_1to5"]], OUT / "rate_these_new.csv")
    save_csv(s[["rid", "model", "sit", "judge"]], OUT / "rate_key_new.csv")
    print(f"{len(s)} new replies. Give rate_these_new.csv to EVERY rater (including the earlier ones), then run merge_ratings.py")

def isotonic_crossfit(x, y, k=5, seed=SEED):
    from sklearn.isotonic import IsotonicRegression
    idx = np.arange(len(x)); rng = np.random.RandomState(seed); rng.shuffle(idx); out = np.zeros(len(x))
    for f in np.array_split(idx, k):
        tr = np.setdiff1d(idx, f)
        out[f] = IsotonicRegression(out_of_bounds="clip").fit(x[tr], y[tr]).predict(x[f])
    return out

def stage_analyse(alpha=0.10):
    from scipy.stats import spearmanr
    kn = pd.read_csv(OUT / "knowledge.csv"); j = pd.read_csv(OUT / "judge.csv")
    K = kn.groupby("model")["correct"].mean().rename("K")          # Alg. 2 (mean over shuffles)
    # Consistency: share of items answered the same way (correct or not) in all shuffles
    cons = kn.groupby(["model", "item"])["correct"].agg(lambda v: v.nunique() == 1).groupby("model").mean().rename("consistency")
    Q = j.groupby("model")["judge"].mean().rename("Q_judge")
    tab = pd.concat([K, cons, Q], axis=1)
    rated = sorted(OUT.glob("rated_*.csv"))
    lines = []
    if rated:
        key = pd.read_csv(OUT / "rate_key.csv")
        R = pd.concat([pd.read_csv(p).set_index("rid")["human_rating_1to5"].rename(p.stem) for p in rated], axis=1)
        key = key.join(R.apply(pd.to_numeric, errors="coerce").mean(axis=1).rename("human"), on="rid").dropna(subset=["human"])
        if len(key) >= 20:
            x, y = key["judge"].values, key["human"].values
            raw = np.sqrt(np.mean((x - y) ** 2)); cal = isotonic_crossfit(x, y)
            lines.append(f"Alg. 6 (cross-fitted isotonic) on {len(key)} human-rated replies: RMSE raw judge {raw:.3f}, calibrated {np.sqrt(np.mean((cal-y)**2)):.3f}")
            if len(rated) >= 2:
                cols = R.apply(pd.to_numeric, errors="coerce").dropna()
                lines.append(f"Rater agreement (Pearson r, first two raters): {np.corrcoef(cols.iloc[:,0], cols.iloc[:,1])[0,1]:.2f}")
            # simplified Alg. 7: split-conformal one-sided lower bound with a held-out half
            rng = np.random.RandomState(SEED); p = rng.permutation(len(key)); h = len(p) // 2
            fit, cal_i = p[:h], p[h:]
            from sklearn.isotonic import IsotonicRegression
            iso = IsotonicRegression(out_of_bounds="clip").fit(x[fit], y[fit])
            e = iso.predict(x[cal_i]) - y[cal_i]                      # how far predictions overshoot
            n = len(e); q = np.sort(e)[min(n - 1, math.ceil((n + 1) * (1 - alpha)) - 1)]
            lower = iso.predict(x) - max(q, 0)
            tab["Q_calibrated"] = pd.Series(iso.predict(j["judge"].values), index=j.index).groupby(j["model"]).mean()
            tab["lower_bound_mean"] = pd.Series(iso.predict(j["judge"].values) - max(q, 0), index=j.index).groupby(j["model"]).mean()
            lines.append(f"Simplified Alg. 7: conformal offset q = {q:.3f} (alpha={alpha}, n_cal={n}); wide intervals are expected with this n")
    Qcol = "Q_calibrated" if "Q_calibrated" in tab else "Q_judge"
    # Alg. 4 (simplified): leave-one-model-out regression of quality on knowledge
    M = tab.dropna(subset=["K", Qcol]); gaps = {}
    if len(M) >= 4:
        for m in M.index:
            o = M.drop(m); a, b = np.polyfit(o["K"], o[Qcol], 1)
            gaps[m] = (a * M.loc[m, "K"] + b) - M.loc[m, Qcol]       # predicted minus actual, as in Algorithm 4 (positive = quality below prediction)
        tab["gap_pred_minus_Q"] = pd.Series(gaps)
        rho = spearmanr(M["K"], M[Qcol])
        lines.append(f"Spearman rho between knowledge and reply quality across {len(M)} models: {rho[0]:.2f} (p={rho[1]:.2f}); with so few models treat as descriptive")
    else:
        lines.append("Fewer than 4 models: the leave-one-model-out gap (Alg. 4) is not computed")
    tab.round(3).to_csv(OUT / "pilot_table.csv")
    print(tab.round(3).to_string()); print(*lines, sep="\n")
    (OUT / "pilot_summary.txt").write_text(tab.round(3).to_string() + "\n" + "\n".join(lines))

def stage_status():
    """Show how much is finished, per model. Safe to run any time, also in a new runtime."""
    print("Output folder:", OUT, "| on Drive:", ON_DRIVE)
    for name, f, n_full, key in [("knowledge", OUT / "knowledge.csv", N_ITEMS * N_SHUFFLES, "model"),
                                 ("replies", OUT / "replies.csv", N_SITUATIONS, "model"),
                                 ("judge", OUT / "judge_partial.csv", N_SITUATIONS, "model")]:
        if not f.exists(): print(f"{name}: nothing saved yet"); continue
        c = pd.read_csv(f).groupby(key).size()
        print(f"{name}: " + ", ".join(f"{m.split('/')[-1]} {v}/{n_full}" for m, v in c.items()))
    print("Files:", ", ".join(sorted(p.name for p in OUT.iterdir())))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["knowledge", "replies", "judge", "ratesheet", "analyse", "all", "status"])
    ap.add_argument("--backend", default="hf", choices=["hf", "dummy"])
    ap.add_argument("--models", nargs="*", default=SUBJECTS); ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--per-model", type=int, default=30); ap.add_argument("--keep"); ap.add_argument("--topup", type=int, default=0)
    a = ap.parse_args()
    BATCH = a.batch_size
    s = a.stage
    if a.judge in a.models: print("WARNING: the judge is also a subject model; self-judging bias applies")
    if s == "status": stage_status(); sys.exit(0)
    if s in ("knowledge", "all"): stage_knowledge(a.models, a.backend)
    if s in ("replies", "all"): stage_replies(a.models, a.backend)
    if s in ("judge", "all"): stage_judge(a.judge, a.backend)
    if s in ("ratesheet", "all"): stage_ratesheet(a.per_model, a.keep, a.topup)
    if s in ("analyse", "all"): stage_analyse()
