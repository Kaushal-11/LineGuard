"""Upload the Gradio demo to a Hugging Face Space (needs `hf auth login` first).

    python scripts/deploy_space.py --space Kaushalb11/lineguard
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True)
    args = ap.parse_args()

    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="gradio", exist_ok=True)
    files = {
        ROOT / "deploy/space/README.md": "README.md",
        ROOT / "deploy/space/requirements.txt": "requirements.txt",
        ROOT / "app/demo.py": "app.py",
    }
    files.update({p: f"examples/{p.name}" for p in (ROOT / "app/examples").glob("*.jpg")})
    for local, remote in files.items():
        api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=args.space,
                        repo_type="space", commit_message=f"Update {remote}")
    print(f"https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
