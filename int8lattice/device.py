"""设备与分片的便捷导入路径，实现见 :mod:`int8lattice.distributed`。"""

from .distributed import (
    Device,
    DeviceCrashed,
    DeviceError,
    DeviceExited,
    DeviceLost,
    DeviceUnavailable,
    Shard,
    ComputeDevice,
    Worker,
    make_devices,
    devices_for_partition,
)

__all__ = [
    'Device', 'ComputeDevice', 'Worker', 'Shard', 'make_devices',
    'devices_for_partition', 'DeviceError', 'DeviceLost', 'DeviceExited',
    'DeviceCrashed', 'DeviceUnavailable',
]
