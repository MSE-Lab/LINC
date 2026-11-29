"""MCLClustering: ClusteringPort 的外部 mcl 命令行实现。

设计依据: docs/归档/STEP6_MCL亚家族细分.md + 2026-10-02 与用户确认的方案:
- 直接调用系统已安装的外部 `mcl` 二进制(用户已在 conda `linc` 环境中装好),
  不做 `markov_clustering` Python 库的 fallback(与归档文档"优先
  markov_clustering 库"的原始设想不同,按用户本次的明确指示,以系统命令
  为唯一实现)。
- 输入: networkx.Graph(节点=基因id, 边带 weight 属性), 转换为 mcl 的
  `.abc` 格式(每行 "source\\ttarget\\tweight")。
- 输出: mcl 聚类结果(每行一个簇, tab 分隔的成员id列表), 解析为
  List[Set[str]], 与 ClusteringPort.cluster() 的返回类型一致。
- 中间文件(.abc 输入/输出)持久化到 `work_dir` 下以 index_id 命名的子目录,
  不自动清理, 与 mmseqs/diamond adapter 的既有风格保持一致(2026-10-02
  与用户确认)。
"""
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import List, Optional, Set

import networkx as nx

logger = logging.getLogger(__name__)


@dataclass
class MCLConfig:
    """mcl_adapter 的可配置参数。"""

    # 持久化中间文件(.abc 输入/mcl 输出)的存放目录, 运行期间不自动清理, 与 mmseqs_db/
    # diamond_db 的既有约定保持一致。无默认值(代码深度检查问题13, 2026-11-29 与用户确认):
    # 相对路径默认值会让直接使用 Python API 的调用在 cwd 下悄悄生成 `output/linc_work/`、
    # 与 `-o` 脱钩, 且默认路径下两次独立调用会互相覆盖; 因此必须显式指定,
    # 为 None 时 cluster()(有边图)与 cleanup() 会抛 ValueError。
    work_dir: Optional[str] = None
    # subprocess.run 默认无 timeout, 外部工具卡死(极端输入/磁盘满等)会导致
    # 进程永久挂起(工程审查问题8, 2026-10-03 与用户确认)。设为一个较大的
    # 默认值(秒), None 表示不限时, 供极端大数据场景按需调大/关闭。
    timeout_seconds: Optional[int] = 3600


class MCLClustering:
    """ClusteringPort 的外部 mcl 命令行实现(Step6 亚家族细分用途)。"""

    def __init__(self, config: Optional["MCLConfig"] = None) -> None:
        self._config = config or MCLConfig()
        if shutil.which("mcl") is None:
            raise RuntimeError(
                "mcl executable not found: make sure mcl is installed and on PATH "
                "(recommended: conda install -c bioconda mcl), or that the right "
                "conda environment is activated."
            )

    def cluster(
        self,
        graph: nx.Graph,
        inflation: float = 1.5,
        index_id: Optional[str] = None,
        threads: Optional[int] = None,
        **params,
    ) -> List[Set[str]]:
        """用外部 mcl 命令对 graph 做聚类, 返回每个簇的节点集合。

        调用约定(代码深度检查问题12, 2026-11-29 与用户确认, 仅更新文字):
        调用方(FamilyRefineStage)把所有 size >= `mcl_min_component_size`
        (默认 5)的连通分量合并成一张图, 只调用本方法一次; size 小于该阈值的
        小分量(含单个孤立节点)由调用方直接输出为独立家族, 不经过本方法
        (2026-10-02 与用户确认: mcl 对无边输入没有意义)。传入图中仍可能含
        多个互不连通的分量, 由 mcl 自身分别处理。

        无边图的防御性分支: 若 graph 没有任何边, 直接把每个节点作为单独的
        簇返回, 不调用 mcl。当前调用方不会传入无边图, 保留它只是为了避免
        误传时崩溃。

        index_id 为持久化中间文件所在子目录名(`work_dir/index_id/`),
        当前调用方固定传 "all_components"; 同一 index_id 重跑时会先清空并
        覆盖旧结果, 与 mmseqs/diamond adapter 的 `search(tag=...)` 风格保持
        一致。未提供时使用 "default"。

        threads(工程审查问题9, 2026-10-03 与用户确认): 若为非 None 且 > 0,
        追加 mcl 原生的 `-te <threads>` 参数(内部矩阵运算多线程化)。由于
        调用方是"全图一次 mcl 调用", 多核利用靠 mcl 自身多线程, 而不是在
        Python 层自己管理进程池。
        """
        if graph.number_of_edges() == 0:
            return [{node} for node in graph.nodes]

        self._require_work_dir()
        index_id = index_id or "default"
        work_dir = os.path.join(self._config.work_dir, index_id)
        shutil.rmtree(work_dir, ignore_errors=True)
        os.makedirs(work_dir, exist_ok=True)

        abc_path = os.path.join(work_dir, "input.abc")
        output_path = os.path.join(work_dir, "output.mcl")
        self._write_abc(graph, abc_path)

        cmd = [
            "mcl", abc_path, "--abc",
            "-I", str(inflation),
            "-o", output_path,
        ]
        if threads:
            cmd.extend(["-te", str(threads)])
        logger.debug("Running mcl: %s", " ".join(cmd))
        try:
            subprocess.run(
                cmd, check=True, capture_output=True, text=True,
                timeout=self._config.timeout_seconds,
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                f"mcl failed (returncode={exc.returncode}): {exc.stderr}"
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"mcl timed out (limit {self._config.timeout_seconds} s); "
                "the graph may be too large or the tool may be stuck; raise "
                "--tool-timeout (CLI; 0 = no limit) or MCLConfig.timeout_seconds (Python API) to extend the limit."
            ) from exc

        return self._parse_output(output_path)

    def cleanup(self, index_id: Optional[str] = None) -> None:
        """删除 `cluster(index_id=...)` 落盘的 `work_dir/index_id/` 中间文件
        子目录(.abc 输入/mcl 原生输出), 数据管理优化第3项(2026-10-03 与
        用户确认): 结果已被 `cluster()` 调用方解析并转存进
        `OrthologFamily` 列表, 中间文件不再被后续步骤读取。
        """
        if not index_id:
            return
        self._require_work_dir()
        shutil.rmtree(os.path.join(self._config.work_dir, index_id), ignore_errors=True)

    def _require_work_dir(self) -> None:
        if not self._config.work_dir:
            raise ValueError(
                "MCLConfig.work_dir is not set: persisting mcl intermediate files needs an "
                "explicit directory (the CLI sets it to <output_dir>/linc_work/mcl)."
            )

    @staticmethod
    def _write_abc(graph: nx.Graph, path: str) -> None:
        # 按 (u, v) 字典序排序后再写入, 消除 networkx 图边遍历顺序(取决于
        # 节点/边插入顺序)带来的非确定性, 与项目中 mmseqs/diamond 结果排序
        # 的既有原则保持一致。
        edges = sorted(
            ((min(u, v), max(u, v), data.get("weight", 1.0))
             for u, v, data in graph.edges(data=True)),
        )
        with open(path, "w", encoding="utf-8") as fh:
            for u, v, weight in edges:
                fh.write(f"{u}\t{v}\t{weight}\n")

    @staticmethod
    def _parse_output(path: str) -> List[Set[str]]:
        clusters: List[Set[str]] = []
        if not os.path.exists(path):
            return clusters
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                members = set(line.split("\t"))
                clusters.append(members)
        return clusters
