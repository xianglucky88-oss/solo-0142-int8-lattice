"""公开运行时入口：单设备 :func:`predict` 与多设备分片协同执行。

多设备实现见 :mod:`int8lattice.distributed`；本模块按项目职责中的
``runtime`` 模块聚合公开入口。
"""

from .executor import predict
from .result import Prediction
from .distributed import (
    Batch,
    BatchEntry,
    BatchProgress,
    BatchReceipt,
    Device,
    DistributedCluster,
    DistributedExecutor,
    DistributedRuntime,
    Fleet,
    InputCollector,
    Partition,
    Shard,
    Version,
    Cluster,
    create_cluster,
    deploy,
    predict_distributed,
    run_distributed,
)

__all__ = [
    'predict', 'Prediction',
    'DistributedCluster', 'DistributedExecutor', 'DistributedRuntime', 'Cluster', 'Fleet',
    'Device', 'Shard', 'Partition', 'Version',
    'Batch', 'BatchEntry', 'BatchReceipt', 'BatchProgress', 'InputCollector',
    'create_cluster', 'deploy', 'predict_distributed', 'run_distributed',
]
