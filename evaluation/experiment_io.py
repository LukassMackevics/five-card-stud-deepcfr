from __future__ import annotations

import csv
import hashlib
import json
import shutil
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()



def source_hashes(repo_root: Path, relative_paths: list[str]) -> dict[str, str]:
    """Return SHA-256 hashes for protocol-critical source files."""
    root = Path(repo_root)
    return {rel: sha256_file(root / rel) for rel in relative_paths}


def prepare_output(path: Path, *, overwrite: bool, resume: bool) -> None:
    path = Path(path)
    if overwrite and path.exists():
        shutil.rmtree(path)
    if path.exists() and any(path.iterdir()) and not resume:
        raise SystemExit(
            f"Output directory is not empty: {path}\n"
            "Use --resume to continue a partial deterministic run or --overwrite to restart."
        )
    path.mkdir(parents=True, exist_ok=True)


def read_csv_rows(path: Path) -> list[dict]:
    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return []
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def ensure_run_lock(output_dir: Path, spec: dict) -> None:
    """Refuse to resume into a directory created by a different protocol."""
    output_dir = Path(output_dir)
    lock_path = output_dir / "RUN_LOCK.json"
    canonical = json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    payload = {"sha256": digest, "spec": spec}
    if lock_path.exists():
        existing = json.loads(lock_path.read_text(encoding="utf-8"))
        if existing.get("sha256") != digest:
            raise SystemExit(
                "RUN_LOCK mismatch: this output directory belongs to a different protocol.\n"
                f"Existing: {existing.get('sha256')}\nCurrent:  {digest}\n"
                "Use a new output directory or restart with --overwrite."
            )
        return
    write_json(lock_path, payload)
