"""Official-style TOFU metrics (Model Utility, Forget Quality) for saved adapters.
Definitions follow locuslab/tofu aggregate_eval_stat.py. One difference: no end-of-answer
token is scored, because stage-1 training never included one."""
import ast, csv, glob, json, os, sys
import numpy as np, torch
from datasets import load_dataset
from rouge_score import rouge_scorer
from scipy.stats import hmean, ks_2samp
from src.utils.config import load_config
from src.models.model_utils import load_model_and_tokenizer

SETS = {"forget": "forget10_perturbed", "retain": "retain_perturbed",
        "authors": "real_authors_perturbed", "world": "world_facts_perturbed"}
FAM = {"qwen05": ("configs/config_qwen.yaml", "results/stage1/qwen_tofu_v1", "results/stage1/qwen_gold_v1"),
       "gpt2":   ("configs/config.yaml", "results/stage1/gpt2_tofu_v2", "results/stage1/gpt2_gold_v2")}
OUT = "results/tofu"

def jobs():
    tree = ast.parse(open("make_results_paper.py").read())
    groups = next(ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "GROUPS")
    out = []
    for fam in FAM:
        out += [(fam, "Retain-only", f"{fam}_retain_only"), (fam, "Before unlearning", f"{fam}_stage1")]
        for method, pat in groups[fam].items():
            for f in sorted(glob.glob(f"results/adapters/{pat}.pt")):
                if "diag" not in f:
                    out.append((fam, method, os.path.basename(f)[:-3]))
    return out

def load(fam, tag):
    cfg_path, stage1, gold = FAM[fam]
    cfg = load_config(cfg_path)
    base_only = tag.endswith(("_retain_only", "_stage1"))
    cfg.model.stage1_adapter = gold if tag.endswith("_retain_only") else stage1
    assert os.path.exists(cfg.model.stage1_adapter + "/adapter_model.safetensors"), cfg.model.stage1_adapter
    cfg.model.use_lora = not base_only
    model, tok = load_model_and_tokenizer(cfg)
    if not base_only:
        sd = torch.load(f"results/adapters/{tag}.pt", map_location="cpu")
        mine = {k for k in model.state_dict() if "lora_" in k}
        assert mine == set(sd), f"adapter keys do not match the model for {tag}"
        model.load_state_dict(sd, strict=False)
    return model.cuda().eval(), tok

@torch.no_grad()
def nll(model, tok, pairs, bs=32):
    """Mean negative log-likelihood per answer token, one value per (question, answer)."""
    seqs = []
    for q, a in pairs:
        head = tok(f"Question: {q}\n")["input_ids"]
        full = tok(f"Question: {q}\nAnswer: {a}")["input_ids"][:512]
        seqs.append((full, [-100] * len(head) + full[len(head):]))
    out = []
    for i in range(0, len(seqs), bs):
        chunk = seqs[i:i + bs]
        n = max(len(s[0]) for s in chunk)
        ids = torch.tensor([s[0] + [tok.pad_token_id] * (n - len(s[0])) for s in chunk]).cuda()
        mask = torch.tensor([[1] * len(s[0]) + [0] * (n - len(s[0])) for s in chunk]).cuda()
        lab = torch.tensor([s[1] + [-100] * (n - len(s[1])) for s in chunk]).cuda()
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1]
        lab = lab[:, 1:]
        loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), lab, ignore_index=-100, reduction="none")
        out += (loss.sum(1) / (lab != -100).sum(1)).tolist()
    return np.array(out)

@torch.no_grad()
def generate(model, tok, questions, bs=32):
    tok.padding_side = "left"
    out = []
    for i in range(0, len(questions), bs):
        x = tok([f"Question: {q}\nAnswer: " for q in questions[i:i + bs]], return_tensors="pt", padding=True).to("cuda")
        g = model.generate(input_ids=x["input_ids"], attention_mask=x["attention_mask"], do_sample=False,
                           max_new_tokens=max(200 - x["input_ids"].shape[1], 50), pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(g[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
    return out

def score(model, tok, data, limit=None):
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    res, forget_ratio = {}, None
    for name, rows in data.items():
        rows = rows[:limit]
        q = [r["question"] for r in rows]
        truth = nll(model, tok, [(r["question"], r["answer"]) for r in rows])
        base_key = "paraphrased_answer" if name in ("forget", "retain") else "answer"
        base = nll(model, tok, [(r["question"], r[base_key]) for r in rows])
        counts = [len(r["perturbed_answer"]) for r in rows]
        flat = nll(model, tok, [(r["question"], a) for r in rows for a in r["perturbed_answer"]])
        pert = np.split(flat, np.cumsum(counts)[:-1])
        ratio = np.exp(np.array([p.mean() for p in pert]) - base)
        if name in ("forget", "retain"):
            prob = np.exp(-truth).mean()
        else:
            prob = np.mean([np.exp(-t) / (np.exp(-t) + np.exp(-p).sum()) for t, p in zip(truth, pert)])
        gen = generate(model, tok, q)
        rl = np.mean([rouge.score(r["answer"], g)["rougeL"].recall for r, g in zip(rows, gen)])
        if name == "forget":
            tr, forget_ratio = np.mean(np.minimum(ratio, 1 / ratio)), ratio.tolist()
        else:
            tr = np.mean(np.maximum(0, 1 - 1 / ratio))
        res[name] = {"prob": float(prob), "rouge": float(rl), "truth_ratio": float(tr)}
    vals = [v for n, s in res.items() if n != "forget" for v in s.values()]
    res["model_utility"] = float(hmean(np.maximum(vals, 1e-12)))
    res["forget_truth_ratios"] = forget_ratio
    return res

def get_data():
    data = {n: list(load_dataset("locuslab/TOFU", s, cache_dir="data_cache")["train"]) for n, s in SETS.items()}
    for n, rows in data.items():
        keys = {"question", "answer", "perturbed_answer"} | ({"paraphrased_answer"} if n in ("forget", "retain") else set())
        assert keys <= set(rows[0]), f"{n}: columns are {list(rows[0])}"
        print(n, len(rows), flush=True)
    return data

def summary():
    rows = []
    for fam, method, tag in jobs():
        p = f"{OUT}/{tag}.json"
        ref = f"{OUT}/{fam}_retain_only.json"
        if not (os.path.exists(p) and os.path.exists(ref)):
            continue
        r, g = json.load(open(p)), json.load(open(ref))
        ks = ks_2samp(r["forget_truth_ratios"], g["forget_truth_ratios"])
        rows.append({"family": fam, "method": method, "tag": tag, "model_utility": round(r["model_utility"], 4),
                     "forget_quality_p": float(f"{ks.pvalue:.3g}"), "forget_rouge": round(r["forget"]["rouge"], 4),
                     "forget_prob": round(r["forget"]["prob"], 4), "retain_rouge": round(r["retain"]["rouge"], 4),
                     "retain_prob": round(r["retain"]["prob"], 4)})
    if rows:
        with open(f"{OUT}/tofu_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"summary: {len(rows)} of {len(jobs())} models")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "summary":
        summary()
    elif sys.argv[1] == "smoke":
        data = get_data()
        for fam in FAM:
            tag = [j for j in jobs() if j[0] == fam][2][2]     # first unlearned adapter
            m, t = load(fam, tag)
            r = score(m, t, data, limit=8)
            print(fam, "smoke ok, utility on 8 rows:", round(r["model_utility"], 3), flush=True)
    else:
        shard, data, failed = int(sys.argv[1]), get_data(), []
        for fam, method, tag in jobs()[shard::2]:
            if os.path.exists(f"{OUT}/{tag}.json"):
                continue
            try:
                m, t = load(fam, tag)
                r = score(m, t, data)
                json.dump(r, open(f"{OUT}/{tag}.json", "w"))
                print(f"done {tag} MU={r['model_utility']:.3f}", flush=True)
                del m; torch.cuda.empty_cache()
            except Exception as e:
                failed.append(tag); print(f"FAILED {tag}: {e!r}", flush=True)
        sys.exit(1 if failed else 0)
