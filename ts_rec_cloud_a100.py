"""Launch a recorded, detached TS-Rec SFT run on a single A100."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--root", default="/root/rivermind-data")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--worker", type=Path)
    args = parser.parse_args()
    if args.worker:
        manifest = json.loads((args.worker / "run.json").read_text())
        result = subprocess.run(manifest["command"], cwd=manifest["project"], env=os.environ)
        (args.worker / "exit_code").write_text(str(result.returncode) + "\n")
        sys.exit(result.returncode)

    project = Path(__file__).resolve().parent
    root = Path(args.root).resolve()
    model = root / "models/Qwen2.5-0.5B"
    category = "Industrial_and_Scientific"
    files = ["ts_rec_sft.py", "ts_rec_data.py", "npu_support.py",
             f"data/Amazon/train/{category}_5_2016-10-2018-11.csv",
             f"data/Amazon/valid/{category}_5_2016-10-2018-11.csv",
             f"data/Amazon/index/{category}.index.json",
             f"data/Amazon/index/{category}.item.json",
             f"ts_rec_data/{category}.description_keywords.json"]
    for path in [*(project / f for f in files), *(model / f for f in (
            "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"))]:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%Y%m%d-%H%M%S")
    name = f"ts_rec_{category}_qwen05b_{'smoke' if args.smoke else 'full'}_{stamp}"
    run = root / "runs" / name
    run.mkdir(parents=True)
    output = root / "outputs" / name
    command = [sys.executable, "-u", "ts_rec_sft.py", "--base_model", str(model),
               "--train_file", files[3], "--eval_file", files[4],
               "--sid_index_path", files[5], "--item_meta_path", files[6],
               "--description_path", files[7], "--category", category,
               "--output_dir", str(output), "--batch_size", "8" if args.smoke else "1024",
               "--micro_batch_size", "4", "--num_epochs", "10", "--learning_rate", "0.0003",
               "--cutoff_len", "512", "--seed", "42", "--sample", "8" if args.smoke else "-1"]
    if args.smoke:
        command += ["--max_steps", "1"]
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project, text=True).strip()
    manifest = {"started_at": stamp, "timezone": "Asia/Shanghai", "commit": revision,
                "project": str(project), "output_dir": str(output), "command": command,
                "sha256": {f: hashlib.sha256((project / f).read_bytes()).hexdigest() for f in files}}
    (run / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="8", HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
    with (run / "train.log").open("ab") as log:
        child = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                                  "--worker", str(run)], cwd=project, env=env,
                                 stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
    (run / "pid").write_text(str(child.pid) + "\n")
    (root / "runs" / ("latest-ts-rec-smoke.path" if args.smoke else "latest-ts-rec-sft.path")).write_text(str(run) + "\n")
    print(json.dumps({"pid": child.pid, "run": str(run), "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
