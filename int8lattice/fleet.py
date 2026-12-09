"""多设备机群（fleet）入口的便捷导入路径，实现见 :mod:`int8lattice.distributed`。"""

from .distributed import (
    Device,
    DistributedCluster,
    Fleet,
    Partition,
    Shard,
    Cluster,
    build_partition,
    auto_partition,
    create_cluster,
    deploy,
    predict_distributed,
)

__all__ = [
    'Fleet', 'Cluster', 'DistributedCluster', 'Device', 'Shard', 'Partition',
    'build_partition', 'auto_partition', 'create_cluster', 'deploy', 'predict_distributed',
]
