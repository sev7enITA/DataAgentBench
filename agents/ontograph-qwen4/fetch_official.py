"""Download and verify the data files for the official 54-query cohort."""

import ast
from hashlib import file_digest
from pathlib import Path

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parent / "upstream"
MIRROR = "ruiyingm/DataAgentBench-data"
REVISION = "c078ee2e4d3f82c03d439b19cc027debbe97ed0b"


def datasets():
    module = ast.parse((ROOT / "run_agent.py").read_text())
    return set(next(
        ast.literal_eval(statement.value) for statement in module.body
        if isinstance(statement, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "DATASET_LIST" for target in statement.targets)
    ))


def valid(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest() == expected


def main():
    names = {f"query_{name}" for name in datasets()}
    for row in (ROOT / "dataset_manifest.tsv").read_text().splitlines():
        if not row or row.startswith("#"):
            continue
        name, digest, size_text = row.split("\t")
        if name.split("/")[0] not in names:
            continue
        size = int(size_text)
        local = ROOT / name
        if not valid(local, size, digest):
            print(f"Downloading {name} ({size / 1e6:.1f} MB)", flush=True)
            hf_hub_download(
                repo_id=MIRROR, repo_type="dataset", filename=name,
                revision=REVISION, local_dir=ROOT, token=False,
            )
        if not valid(local, size, digest):
            raise RuntimeError(f"Dataset does not match pinned manifest: {name}")
        print(f"Verified {name}", flush=True)


if __name__ == "__main__":
    main()
