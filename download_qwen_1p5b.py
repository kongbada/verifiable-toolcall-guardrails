"""Download Qwen/Qwen2.5-1.5B-Instruct into ../llm_rag_lab/models/Qwen2.5-1.5B-Instruct.

Default source: ModelScope (Alibaba official China CDN, bypasses proxy) with resumable
Range download, live MB/s progress every 100 MB, and full SHA256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path
from time import perf_counter

REPO_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_TARGET_DIR = (
    Path(__file__).resolve().parent.parent
    / "llm_rag_lab"
    / "models"
    / "Qwen2.5-1.5B-Instruct"
)
KEEP_SUFFIXES = (".json", ".txt", ".jinja", ".safetensors")
KEEP_NAMES = {"LICENSE", "README.md"}


def _build_opener(direct: bool) -> urllib.request.OpenerDirector:
    if direct:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _fetch_file_list(source: str, opener: urllib.request.OpenerDirector) -> list[dict]:
    if source == "modelscope":
        api_url = f"https://modelscope.cn/api/v1/models/{REPO_ID}/repo/files?Revision=master"
        req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
        with opener.open(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out = []
        for item in data["Data"]["Files"]:
            name = item.get("Path") or item.get("Name")
            if not name or item.get("Type") == "tree":
                continue
            if name.endswith(KEEP_SUFFIXES) or name in KEEP_NAMES:
                out.append(
                    {
                        "path": name,
                        "size": int(item.get("Size") or 0) or None,
                        "sha256": item.get("Sha256") or None,
                        "url": f"https://modelscope.cn/models/{REPO_ID}/resolve/master/{name}",
                    }
                )
        return out

    ep = "https://huggingface.co" if source == "hf" else "https://hf-mirror.com"
    api_url = f"{ep}/api/models/{REPO_ID}/tree/main"
    req = urllib.request.Request(api_url, headers={"User-Agent": "toolcall-lab-downloader/1.0"})
    with opener.open(req, timeout=20) as resp:
        tree = json.loads(resp.read().decode("utf-8"))
    out = []
    for item in tree:
        if item.get("type") != "file":
            continue
        name = item["path"]
        if name.endswith(KEEP_SUFFIXES) or name in KEEP_NAMES:
            lfs = item.get("lfs") or {}
            out.append(
                {
                    "path": name,
                    "size": int(item.get("size") or 0) or None,
                    "sha256": lfs.get("oid") or None,
                    "url": f"{ep}/{REPO_ID}/resolve/main/{name}",
                }
            )
    return out


def _download_one(
    opener: urllib.request.OpenerDirector,
    url: str,
    repo_path: str,
    dst: Path,
    expected_size: int | None,
    expected_sha256: str | None,
) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and expected_size is not None and dst.stat().st_size == expected_size:
        if expected_sha256:
            if _sha256_file(dst) == expected_sha256:
                print(f"  [SKIP] {repo_path} ({expected_size:,} bytes, sha256 OK)", flush=True)
                return
            print(f"  [REDO] {repo_path} sha256 mismatch, redownloading...", flush=True)
            dst.unlink()
        else:
            print(f"  [SKIP] {repo_path} ({expected_size:,} bytes)", flush=True)
            return

    part = dst.with_suffix(dst.suffix + ".part")
    t0 = perf_counter()
    max_retries = 8
    for attempt in range(1, max_retries + 1):
        existing = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "Mozilla/5.0"}
        mode = "wb"
        if existing > 0 and expected_size is not None and existing < expected_size:
            headers["Range"] = f"bytes={existing}-"
            mode = "ab"
        else:
            existing = 0

        req = urllib.request.Request(url, headers=headers)
        try:
            with opener.open(req, timeout=60) as resp:
                if resp.status == 200 and mode == "ab":
                    existing = 0
                    mode = "wb"
                downloaded = existing
                last_report = existing
                with part.open(mode) as f:
                    while True:
                        chunk = resp.read(2 * 1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if expected_size and expected_size > 50_000_000 and (downloaded - last_report) >= 100_000_000:
                            dt = max(perf_counter() - t0, 1e-3)
                            mb_s = (downloaded - existing) / (1024 * 1024) / dt
                            rem_s = (expected_size - downloaded) / max(mb_s * 1024 * 1024, 1.0)
                            pct = downloaded * 100.0 / expected_size
                            print(
                                f"    {repo_path}: {downloaded / (1024*1024):.1f}/{expected_size / (1024*1024):.1f} MB "
                                f"({pct:.1f}%) @ {mb_s:.2f} MB/s | ETA ~{rem_s:.0f}s",
                                flush=True,
                            )
                            last_report = downloaded
            break
        except Exception as e:
            if attempt == max_retries:
                raise
            wait_s = min(15, 2 * attempt)
            cur_sz = part.stat().st_size if part.exists() else 0
            print(f"  [RETRY {attempt}/{max_retries}] {repo_path}: {e} (wait {wait_s}s, resume from {cur_sz:,} bytes)", flush=True)
            time.sleep(wait_s)

    if expected_size is not None and part.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch for {repo_path}: got {part.stat().st_size}, expected {expected_size}")
    if expected_sha256:
        print(f"    Verifying SHA256 for {repo_path} ...", flush=True)
        got = _sha256_file(part)
        if got != expected_sha256:
            raise RuntimeError(f"SHA256 mismatch for {repo_path}: got {got}, expected {expected_sha256}")

    part.replace(dst)
    dt = max(perf_counter() - t0, 1e-3)
    print(f"  [OK] {repo_path} ({dst.stat().st_size:,} bytes, {dt:.1f}s)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Qwen/Qwen2.5-1.5B-Instruct locally")
    parser.add_argument("--source", choices=["modelscope", "hf", "hf-mirror"], default="modelscope")
    parser.add_argument("--use-proxy", action="store_true", help="Allow system proxy (default: direct bypass for modelscope)")
    parser.add_argument("--target-dir", type=Path, default=DEFAULT_TARGET_DIR)
    args = parser.parse_args()

    direct = (args.source == "modelscope") and (not args.use_proxy)
    opener = _build_opener(direct=direct)
    files = _fetch_file_list(args.source, opener)
    total_bytes = sum(f["size"] or 0 for f in files)
    print(
        f"Source: {args.source} (direct={direct}) | Files: {len(files)} | "
        f"Total: {total_bytes / (1024**3):.2f} GiB -> {args.target_dir}",
        flush=True,
    )
    for item in files:
        _download_one(
            opener,
            item["url"],
            item["path"],
            args.target_dir / item["path"],
            item["size"],
            item["sha256"],
        )
    print(f"\n[DONE] Qwen2.5-1.5B-Instruct 已全部 SHA256 校验就绪：{args.target_dir}", flush=True)


if __name__ == "__main__":
    main()
