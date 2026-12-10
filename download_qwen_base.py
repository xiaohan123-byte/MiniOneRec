"""Download and verify the Qwen2.5-0.5B files needed by cloud SFT."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from urllib.request import urlopen


def file_matches(path, info):
    if not path.is_file() or path.stat().st_size != info["size"]:
        return False
    if info.get("lfs"):
        digest = hashlib.sha256()
        expected = info["lfs"]["sha256"]
    else:
        digest = hashlib.sha1(b"blob " + str(info["size"]).encode() + b"\0")
        expected = info["blobId"]
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def download(destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    repo = "Qwen/Qwen2.5-0.5B"
    with urlopen(f"{endpoint}/api/models/{repo}?blobs=true", timeout=30) as response:
        metadata = json.load(response)
    names = {
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "vocab.json", "merges.txt", "model.safetensors",
    }
    files = [info for info in metadata["siblings"] if info["rfilename"] in names]
    if {info["rfilename"] for info in files} != names:
        raise RuntimeError("Model API did not return all required files.")

    def fetch(info):
        name = info["rfilename"]
        target = destination / name
        if file_matches(target, info):
            print(f"Verified {name}", flush=True)
            return
        temporary = destination / (name + ".partial")
        # The mirror caches main URLs. Manifest hashes pin the exact content;
        # a concurrent branch update causes verification to fail, never mix.
        url = f"{endpoint}/{repo}/resolve/main/{name}"
        for attempt in range(3):
            try:
                with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
                    for chunk in iter(lambda: response.read(1024 * 1024), b""):
                        output.write(chunk)
                if not file_matches(temporary, info):
                    raise RuntimeError(f"File size or hash mismatch: {name}")
                temporary.replace(target)
                print(f"Downloaded and verified {name}", flush=True)
                return
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, files))
    manifest = {"repo": repo, "revision": metadata["sha"], "files": files}
    (destination / "download_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Model ready: {destination} (revision {metadata['sha']})")


if __name__ == "__main__":
    download(sys.argv[1])
