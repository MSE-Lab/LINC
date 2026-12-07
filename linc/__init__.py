"""LINC: 增量式基因组比较与序列相似性网络(SSN)构建、MCL 蛋白质家族聚类框架。

包结构:
    core/       领域核心实体 (不依赖任何外部工具)
    ports/      抽象接口 (Protocol): Aligner / Storage / Clustering
    adapters/   Port 的具体实现: mmseqs / diamond / mcl / union_find / file_repo
    engine/     增量引擎: 五个 Stage 串联核心算法
    pan/        泛基因组统计、图表与 HTML 报告
    utils/      通用工具、文件锁与运行报告
"""

__version__ = "0.1.0"
