"""UnionFindClustering: ClusteringPort 的连通分量聚类实现。

用于 Step2 基因组内自聚类:
输入一张已按相似度阈值过滤好的图(节点=基因, 边=满足阈值的相似关系),
输出若干个互不相交的节点集合(每个集合即一个簇)。

直接委托成熟图库 `networkx.connected_components`, 避免在 Python 层重复实现并查集。
注意: 阈值过滤(Cutoff-I 判定)不是本 adapter 的职责, 应在构造 graph 时
(或调用方 Stage 中)已经完成, 本 adapter 只做"连通性"计算。
"""
from typing import Optional

import networkx as nx


class UnionFindClustering:
    """ClusteringPort 的连通分量实现。"""

    def cluster(self, graph: nx.Graph, **params) -> list[set[str]]:
        """以图的边为合并依据, 返回每个连通分量的节点集合。

        孤立节点(无任何边)也会作为单独的簇返回, 对应"孤儿基因"场景。
        """
        return [set(component) for component in nx.connected_components(graph)]

    def cleanup(self, index_id: Optional[str] = None) -> None:
        """无落盘中间文件, 为满足 ClusteringPort 接口保留空操作。"""
        return None
