"""运行元数据与可复现性记录(`<-o>/run_manifest.json`)。

只放不依赖命令行的纯函数: 取外部工具版本、计算输入文件 sha256 清单、读取/追加/原子写入 manifest。

文件结构: `{"schema_version": 1, "runs": [record, ...]}`。每次成功的 `run`/`--resume`/`-a` 追加一条记录;
全新 `run` 从空列表重新开始。manifest 缺失或损坏只打 warning 并重新开始, 任何失败都不应中断主流程(由调用方保证)。
"""
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime
from typing import Dict, Iterable, List, Optional

from .. import __version__ as LINC_VERSION

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "run_manifest.json"
SCHEMA_VERSION = 1

# 取版本号的命令; 输出格式未逐一实测, 只取第一行非空文本并设超时。
_VERSION_COMMANDS: Dict[str, List[str]] = {
    "mmseqs": ["mmseqs", "version"],
    "diamond": ["diamond", "version"],
    "mcl": ["mcl", "--version"],
}
_VERSION_TIMEOUT_SECONDS = 10
_SHA256_CHUNK_BYTES = 1024 * 1024


def get_tool_version(tool: str) -> Optional[str]:
    """返回外部工具版本命令输出的第一行非空文本; 取不到(未安装/超时/出错/无输出)返回 None。"""
    command = _VERSION_COMMANDS.get(tool)
    if command is None:
        return None
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_VERSION_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    # 部分工具把版本打在 stderr。
    for text in (completed.stdout, completed.stderr):
        for line in (text or "").splitlines():
            line = line.strip()
            if line:
                return line
    return None


def collect_tool_versions(aligner_backend: str) -> Dict[str, Optional[str]]:
    """本次实际用到的外部工具版本: 所选比对后端加 mcl。"""
    return {
        aligner_backend: get_tool_version(aligner_backend),
        "mcl": get_tool_version("mcl"),
    }


def file_sha256(path: str) -> str:
    """流式计算文件 sha256(十六进制)。"""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_SHA256_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_input_manifest(file_paths: Iterable[str]) -> List[dict]:
    """输入 FASTA 清单: 文件名、字节数、sha256, 按文件名排序。"""
    entries = []
    for path in file_paths:
        entries.append(
            {
                "name": os.path.basename(path),
                "size": os.path.getsize(path),
                "sha256": file_sha256(path),
            }
        )
    return sorted(entries, key=lambda item: item["name"])


def now_iso() -> str:
    """带时区的本地时间(秒精度)。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def build_run_record(
    *,
    mode: str,
    started_at: str,
    finished_at: str,
    wall_seconds: float,
    tools: Dict[str, Optional[str]],
    config: dict,
    runtime_options: dict,
    inputs: dict,
    stage_seconds: Dict[str, Optional[float]],
    results: dict,
) -> dict:
    """组装一条运行记录。`stage_seconds` 缺失的阶段记 None。"""
    stage_names = ("load", "intra", "join", "ssn", "family")
    return {
        "mode": mode,
        "started_at": started_at,
        "finished_at": finished_at,
        "wall_seconds": round(wall_seconds, 3),
        "linc_version": LINC_VERSION,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "tools": tools,
        "config": config,
        "runtime_options": runtime_options,
        "inputs": inputs,
        "stage_seconds": {name: stage_seconds.get(name) for name in stage_names},
        "results": results,
    }


def load_manifest(path: str) -> dict:
    """读取 manifest; 不存在返回空结构, 损坏(非 JSON/结构不对)打 warning 后返回空结构。"""
    empty = {"schema_version": SCHEMA_VERSION, "runs": []}
    if not os.path.exists(path):
        return empty
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError) as exc:
        logger.warning("Run manifest %s is unreadable (%s); starting a new one", path, exc)
        return empty
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
        logger.warning("Run manifest %s has an unexpected structure; starting a new one", path)
        return empty
    data["schema_version"] = SCHEMA_VERSION
    return data


def write_manifest_atomic(path: str, data: dict) -> None:
    """先写 `.tmp` 再 `os.replace`, 不加 fsync(运行元数据不是恢复所需状态)。"""
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        # 写入或改名失败时清理残留的 .tmp, 异常原样抛出
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def append_run_record(output_dir: str, record: dict, *, fresh: bool) -> str:
    """把 `record` 追加到 `<output_dir>/run_manifest.json` 并返回该路径。

    `fresh=True`(全新 `run`)时不沿用已有内容, 从空列表重新开始。
    """
    path = os.path.join(output_dir, MANIFEST_FILENAME)
    manifest = {"schema_version": SCHEMA_VERSION, "runs": []} if fresh else load_manifest(path)
    manifest["runs"].append(record)
    write_manifest_atomic(path, manifest)
    return path
