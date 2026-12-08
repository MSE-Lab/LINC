"""通用文件 I/O 辅助函数: 流式 sha256 与原子落盘(TSV / JSON)。"""

import hashlib
import json
import os
from typing import Any, Callable, Iterable, Mapping, Sequence

_SHA256_CHUNK_BYTES = 1 << 20


def file_sha256(path: str, chunk_bytes: int = _SHA256_CHUNK_BYTES) -> str:
    """分块流式计算文件的 sha256(十六进制)。"""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _default_cell(value: object) -> str:
    return "" if value is None else str(value)


def atomic_write_json(path: str, data: Any) -> str:
    """先写 `.tmp` 再 `os.replace` 原子写出 JSON(不加 fsync), 返回 `path`。"""
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return path


def atomic_write_tsv(
    path: str,
    columns: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
    *,
    cell_formatter: Callable[[Any], str] = _default_cell,
) -> str:
    """先写 `.tmp` 再 `os.replace` 原子写出 TSV(不加 fsync), 返回 `path`。"""
    tmp_path = path + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write("\t".join(columns) + "\n")
            fh.writelines(
                "\t".join(cell_formatter(row.get(column)) for column in columns) + "\n"
                for row in rows
            )
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
    return path
