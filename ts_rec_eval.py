"""Evaluate TS-Rec with its training prompt and catalog-constrained beam search."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from collections import Counter


def recommendation_metrics(records, catalog, ks=(1, 3, 5, 10, 20, 50)):
    if not records:
        raise ValueError("No evaluation records")
    hits = {k: 0 for k in ks}
    gains = {k: 0.0 for k in ks}
    invalid = duplicates = total = 0
    for row in records:
        target = row["output"].strip()
        predictions = [value.strip() for value in row["predict"]]
        if target not in catalog or len(predictions) < max(ks):
            raise ValueError("Unknown target or too few predictions")
        invalid += sum(value not in catalog for value in predictions)
        duplicates += len(predictions) - len(set(predictions))
        total += len(predictions)
        rank = predictions.index(target) + 1 if target in predictions else math.inf
        for k in ks:
            if rank <= k:
                hits[k] += 1
                gains[k] += 1 / math.log2(rank + 1)
    return {"samples": len(records), "predictions": total,
            "invalid_predictions": invalid, "invalid_rate": invalid / total,
            "duplicate_predictions": duplicates,
            "metrics": {str(k): {"HR": hits[k] / len(records),
                                  "NDCG": gains[k] / len(records)} for k in ks}}


def evaluate(args, output):
    import npu_support  # noqa: F401
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor
    from ts_rec_data import SidSFTDataset
    from tqdm import tqdm

    transformers.set_seed(42)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    started = time.monotonic()
    index = json.loads(Path(args.index).read_text())
    sid_counts = Counter("".join(sid) for sid in index.values())
    catalog = set(sid_counts)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    trie = {}
    max_tokens = 0
    for sid in sorted(catalog):
        ids = tokenizer.encode(sid + "\n", add_special_tokens=False) + [tokenizer.eos_token_id]
        max_tokens = max(max_tokens, len(ids))
        for i, token in enumerate(ids):
            trie.setdefault(tuple(ids[:i]), set()).add(token)
    trie = {prefix: sorted(values) for prefix, values in trie.items()}
    dataset = SidSFTDataset(args.test, tokenizer, test=True, sample=args.sample, seed=42)
    # This class uses exactly the prompt used to train TS-Rec; no target tokens are included.
    targets = dataset.data["item_sid"].astype(str).tolist()
    if any(target not in catalog for target in targets):
        raise ValueError("Test targets are missing from the SID catalog")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda")
    model.eval()
    model.config.use_cache = True

    class CatalogConstraint(LogitsProcessor):
        def __init__(self, prompt_length):
            self.prompt_length = prompt_length

        def __call__(self, input_ids, scores):
            prefixes = input_ids[:, self.prompt_length:].tolist()
            mask = torch.full_like(scores, float("-inf"))
            for i, prefix in enumerate(prefixes):
                if tokenizer.eos_token_id in prefix:
                    allowed = [tokenizer.eos_token_id]
                else:
                    allowed = trie.get(tuple(prefix))
                    if not allowed:
                        raise RuntimeError(f"Unexpected generated prefix: {prefix}")
                mask[i, allowed] = 0
            return scores + mask

    records = []
    predictions_path = output / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as stream:
        for start in tqdm(range(0, len(dataset), args.batch_size), desc="Top-K evaluation"):
            features = [dataset[i] for i in range(start, min(start + args.batch_size, len(dataset)))]
            batch = tokenizer.pad(features, padding=True, return_tensors="pt").to(model.device)
            width = batch["input_ids"].shape[1]
            with torch.inference_mode():
                sequences = model.generate(
                    **batch, num_beams=args.beams, num_return_sequences=args.beams,
                    do_sample=False, length_penalty=0.0, max_new_tokens=max_tokens,
                    pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
                    use_cache=True, output_scores=False, return_dict_in_generate=False,
                    logits_processor=[CatalogConstraint(width)],
                )
            decoded = tokenizer.batch_decode(sequences[:, width:], skip_special_tokens=True)
            for offset in range(len(features)):
                row = {"test_row": int(dataset.data.index[start + offset]),
                       "output": targets[start + offset],
                       "predict": [s.strip() for s in decoded[offset * args.beams:(offset + 1) * args.beams]]}
                if (len(set(row["predict"])) != args.beams
                        or any(s not in catalog for s in row["predict"])):
                    raise RuntimeError("Beam search returned invalid or duplicate recommendations")
                stream.write(json.dumps(row) + "\n")
                records.append(row)
            stream.flush()
    ks = tuple(k for k in (1, 3, 5, 10, 20, 50) if k <= args.beams)
    metrics = recommendation_metrics(records, catalog, ks)
    metrics.update(elapsed_seconds=time.monotonic() - started, catalog_items=len(index),
                   catalog_sids=len(catalog), evaluation_unit="SID (repository protocol)",
                   colliding_sids=sum(n > 1 for n in sid_counts.values()),
                   items_with_colliding_sids=sum(n for n in sid_counts.values() if n > 1),
                   test_targets_with_colliding_sids=sum(sid_counts[t] > 1 for t in targets),
                   beams=args.beams, prompt="ts_rec_data.SidSFTDataset(test=True)",
                   model=str(Path(args.model).resolve()), test=str(Path(args.test).resolve()),
                   torch_version=torch.__version__, transformers_version=transformers.__version__)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--test", default="data/Amazon/test/Industrial_and_Scientific_5_2016-10-2018-11.csv")
    parser.add_argument("--index", default="data/Amazon/index/Industrial_and_Scientific.index.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--beams", type=int, default=50)
    parser.add_argument("--sample", type=int, default=-1)
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.beams < 1:
        parser.error("batch size and beams must be positive")
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "run.json").exists():
        parser.error("Output directory already contains a run")
    files = [Path(__file__), Path("ts_rec_data.py"), Path(args.test), Path(args.index),
             Path(args.model) / "config.json", Path(args.model) / "model.safetensors",
             Path(args.model) / "tokenizer.json"]
    manifest = {"arguments": vars(args),
                "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    if args.detach:
        command = [sys.executable, "-u", str(Path(__file__).resolve()),
                   *[arg for arg in sys.argv[1:] if arg != "--detach"]]
        with (output / "eval.log").open("ab") as log:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        (output / "pid").write_text(str(child.pid) + "\n")
        print(json.dumps({"pid": child.pid, "output": str(output)}, indent=2))
        return
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    try:
        evaluate(args, output)
    except BaseException:
        (output / "exit_code").write_text("1\n")
        raise
    (output / "exit_code").write_text("0\n")


if __name__ == "__main__":
    main()
