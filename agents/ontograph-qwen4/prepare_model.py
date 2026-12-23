"""Fetch the three pinned public shards into the local run directory."""
from hashlib import file_digest
from pathlib import Path

from huggingface_hub import hf_hub_download

from run_v3 import MODEL_REPO, MODEL_REVISION, ROOT, SHARDS, shard_name


def main():
    directory = ROOT / "models" / "Qwen4-35B-A3B-Q4_K_M"
    for number, (size, expected) in SHARDS.items():
        name = shard_name(number)
        path = Path(hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION,
                                    local_dir=directory, token=False))
        with path.open("rb") as stream:
            if path.stat().st_size != size or file_digest(stream, "sha256").hexdigest() != expected:
                raise RuntimeError(f"Unexpected size or checksum for {name}")
        print(f"Verified {name}")


if __name__ == "__main__":
    main()
