from .calibration import calibrate
from .comparison import compare
from .compiler import compile_graph
from .executor import predict
from .graph import Graph
from .node import Add, Dense, ReLU
from .tensor import Tensor

from .distributed import (
    Batch,
    BatchEntry,
    BatchNotFound,
    BatchProgress,
    BatchReceipt,
    Collector,
    Device,
    DeviceCrashed,
    DeviceError,
    DeviceExited,
    DeviceLost,
    DeviceUnavailable,
    DistributedCluster,
    DistributedError,
    DistributedExecutor,
    DistributedPlan,
    DistributedPredictor,
    DistributedRuntime,
    ExecutionCluster,
    Fleet,
    IdentityTransport,
    InputCollector,
    InputNotFound,
    InferenceCluster,
    MultiDeviceCluster,
    NoDeviceError,
    Partition,
    ResultNotReady,
    Shard,
    ShardPlan,
    Version,
    VersionMismatch,
    WireTransport,
    auto_partition,
    build_partition,
    canonical_fingerprint,
    compare_with_single_device,
    create_cluster,
    decode_tensor,
    deploy,
    encode_tensor,
    exact_equivalence,
    make_devices,
    partition_from_groups,
    partition_plan,
    predict_distributed,
    run_distributed,
    shard_from_nodes,
    version_fingerprint,
    version_id_of,
)

__all__ = ['Add', 'Dense', 'Graph', 'ReLU', 'Tensor', 'calibrate', 'compare', 'compile_graph', 'predict']

from .cohorts import Cohort, CohortResult
from .precision_search import SelectedPrecision, select_precision

__all__ += ['Cohort', 'CohortResult', 'SelectedPrecision', 'select_precision']

__all__ += [
    # 同一个编译版本在多台设备上分片协同执行
    'Version', 'version_fingerprint', 'canonical_fingerprint', 'version_id_of',
    'Shard', 'ShardPlan', 'Partition', 'DistributedPlan',
    'build_partition', 'partition_plan',
    'partition_from_groups', 'auto_partition', 'shard_from_nodes', 'make_devices',
    'Device', 'ComputeDevice', 'Worker',
    'DistributedCluster', 'Cluster', 'DistributedRuntime',
    'DistributedPredictor', 'InferenceCluster', 'ExecutionCluster',
    'DistributedExecutor', 'MultiDeviceCluster', 'Fleet',
    'Batch', 'BatchEntry', 'BatchReceipt', 'BatchProgress',
    'InputCollector', 'Collector',
    'DistributedError', 'VersionMismatch', 'DeviceError', 'DeviceLost',
    'DeviceExited', 'DeviceCrashed', 'DeviceUnavailable', 'NoDeviceError',
    'BatchNotFound', 'InputNotFound', 'ResultNotReady',
    'create_cluster', 'deploy', 'predict_distributed', 'run_distributed',
    'compare_with_single_device', 'exact_equivalence',
    'encode_tensor', 'decode_tensor', 'WireTransport', 'IdentityTransport',
]

# 常用别名显式绑定到包命名空间。
Cluster = DistributedCluster
ComputeDevice = Device
Worker = Device
