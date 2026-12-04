"""Download raw nvidia/When2Call JSONL splits locally and inspect raw schema (AI scaffolding).

Downloads into `data/when2call_raw/` without requiring `datasets` or `pyarrow`
(uses `huggingface_hub`, already installed in .venv), records exact SHA256 & line
counts in `download_manifest.json`, and prints raw field inspection so we never
guess upstream schema details before writing Stage 2 cleaning/dedup code.

Usage:
    python download_when2call.py
    python download_when2call.py --inspect-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "when2call_raw"
MANIFEST_PATH = RAW_DIR / "download_manifest.json"

REPO_ID = "nvidia/When2Call"
PINNED_COMMIT = "0582f7749df63a96fdc3070932e83e72396ace53"
TARGET_FILES = [
    "train/when2call_train_sft.jsonl",
    "train/when2call_train_pref.jsonl",
    "test/when2call_test_mcq.jsonl",
    "test/when2call_test_llm_judge.jsonl",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_lines(path: Path) -> int:
    with path.open("rb") as f:
        return sum(1 for _ in f)


def _download_direct_http(url: str, dst: Path, bypass_proxy: bool) -> None:
    import requests

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    sess = requests.Session()
    if bypass_proxy:
        sess.trust_env = False
    with sess.get(url, stream=True, timeout=(15, 60)) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        got = 0
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
        if total and got != total:
            raise IOError(f"下载不完整：收到 {got} 字节，预期 {total} 字节")
    tmp.replace(dst)


def download_files(endpoint: str | None = None, force: bool = False) -> None:
    base_url = (endpoint or "https://huggingface.co").rstrip("/")
    commit_sha = PINNED_COMMIT
    print(f"连接数据集仓库：{REPO_ID} | endpoint={base_url} | pinned commit={commit_sha}")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    is_cn_mirror = "hf-mirror.com" in base_url

    records: list[dict[str, Any]] = []
    for rel_path in TARGET_FILES:
        local_path = RAW_DIR / rel_path
        if local_path.exists() and not force:
            print(f"已存在本地缓存，跳过重复下载：{rel_path}")
        else:
            url = f"{base_url}/datasets/{REPO_ID}/resolve/{commit_sha}/{rel_path}"
            print(f"正在下载 {rel_path} ...")
            last_err: Exception | None = None
            # For domestic mirror, try bypassing local HTTP proxy first to avoid proxy SSL EOF
            attempts = [True, False] if is_cn_mirror else [False, True]
            for bypass in attempts:
                try:
                    _download_direct_http(url, local_path, bypass_proxy=bypass)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"  [重试] bypass_proxy={bypass} 失败：{type(exc).__name__}: {exc}")
            if last_err is not None:
                raise last_err
        size_bytes = local_path.stat().st_size
        n_lines = count_lines(local_path)
        digest = sha256_file(local_path)
        print(f"  -> {local_path} | {n_lines} 行 | {size_bytes / (1024 * 1024):.2f} MB | sha256={digest[:12]}...")
        records.append(
            {
                "repo_path": rel_path,
                "local_path": str(local_path),
                "bytes": size_bytes,
                "lines": n_lines,
                "sha256": digest,
            }
        )

    tz = timezone(timedelta(hours=8))
    manifest = {
        "repo_id": REPO_ID,
        "commit_sha": commit_sha,
        "downloaded_at": datetime.now(tz).replace(microsecond=0).isoformat(),
        "files": records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n下载清单已保存：{MANIFEST_PATH}")


def inspect_raw_files() -> None:
    print("\n=== 原始 JSONL 字段与样本结构巡检 ===")
    for rel_path in TARGET_FILES:
        p = RAW_DIR / rel_path
        if not p.exists():
            print(f"[MISSING] {p}")
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        print(f"\n--- {rel_path}（共 {len(lines)} 行）---")
        if not lines:
            continue
        first = json.loads(lines[0])
        print("顶层键：", list(first.keys()))

        # Check class / source / tool type distributions where available
        if "correct_answer" in first:
            cls_cnt: dict[str, int] = {}
            src_cnt: dict[str, int] = {}
            tools_type_cnt: dict[str, int] = {}
            for line in lines:
                row = json.loads(line)
                c = str(row.get("correct_answer"))
                cls_cnt[c] = cls_cnt.get(c, 0) + 1
                s = str(row.get("source"))
                src_cnt[s] = src_cnt.get(s, 0) + 1
                t = row.get("tools")
                tk = f"{type(t).__name__}" + (f"[{type(t[0]).__name__}]" if isinstance(t, list) and t else "")
                tools_type_cnt[tk] = tools_type_cnt.get(tk, 0) + 1
            print("correct_answer 分布：", cls_cnt)
            print("source 分布（前 10）：", dict(sorted(src_cnt.items(), key=lambda kv: -kv[1])[:10]))
            print("tools 字段类型分布：", tools_type_cnt)
        elif "chosen_response" in first:
            chosen_has_tc = 0
            chosen_type_cnt: dict[str, int] = {}
            tools_type_cnt3: dict[str, int] = {}
            for line in lines:
                row = json.loads(line)
                ch = row.get("chosen_response")
                chosen_type_cnt[type(ch).__name__] = chosen_type_cnt.get(type(ch).__name__, 0) + 1
                ch_str = json.dumps(ch, ensure_ascii=False) if not isinstance(ch, str) else ch
                if "tool_call" in ch_str.lower() or '"arguments"' in ch_str or '"name"' in ch_str:
                    chosen_has_tc += 1
                t = row.get("tools")
                tk = f"{type(t).__name__}" + (f"[{type(t[0]).__name__}]" if isinstance(t, list) and t else "")
                tools_type_cnt3[tk] = tools_type_cnt3.get(tk, 0) + 1
            print("chosen_response 类型分布：", chosen_type_cnt)
            print("chosen_response 疑似含工具调用条数：", f"{chosen_has_tc}/{len(lines)}")
            print("tools 字段类型分布：", tools_type_cnt3)
        elif "messages" in first:
            msg_len_cnt: dict[int, int] = {}
            roles_cnt: dict[str, int] = {}
            has_toolcall_tag = 0
            tools_type_cnt2: dict[str, int] = {}
            for line in lines:
                row = json.loads(line)
                msgs = row.get("messages", [])
                msg_len_cnt[len(msgs)] = msg_len_cnt.get(len(msgs), 0) + 1
                role_seq = "->".join(str(m.get("role")) for m in msgs)
                roles_cnt[role_seq] = roles_cnt.get(role_seq, 0) + 1
                if msgs and isinstance(msgs[-1].get("content"), str) and "<TOOLCALL>" in msgs[-1]["content"]:
                    has_toolcall_tag += 1
                t = row.get("tools")
                tk = f"{type(t).__name__}" + (f"[{type(t[0]).__name__}]" if isinstance(t, list) and t else "")
                tools_type_cnt2[tk] = tools_type_cnt2.get(tk, 0) + 1
            print("messages 长度分布：", msg_len_cnt)
            print("roles 序列分布（前 5）：", dict(sorted(roles_cnt.items(), key=lambda kv: -kv[1])[:5]))
            print("末尾 assistant 含 <TOOLCALL> 条数：", f"{has_toolcall_tag}/{len(lines)}")
            print("tools 字段类型分布：", tools_type_cnt2)

        # Print 1 compact sample (truncated strings for readability)
        preview: dict[str, Any] = {}
        for k, v in first.items():
            s = json.dumps(v, ensure_ascii=False)
            preview[k] = s if len(s) <= 260 else s[:260] + "...(truncated)"
        print("第 1 条样本预览：")
        for k, v in preview.items():
            print(f"  {k}: {v}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and inspect nvidia/When2Call raw JSONL files")
    parser.add_argument("--inspect-only", action="store_true", help="跳过下载，仅巡检本地已下载文件")
    parser.add_argument("--force", action="store_true", help="强制重新下载所有文件")
    parser.add_argument("--endpoint", type=str, default=None, help="可选 HuggingFace 镜像，例如 https://hf-mirror.com")
    args = parser.parse_args()

    if not args.inspect_only:
        download_files(endpoint=args.endpoint, force=args.force)
    inspect_raw_files()


if __name__ == "__main__":
    main()
