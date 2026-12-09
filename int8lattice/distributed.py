"""同一个编译版本在多台设备上的分片协同执行。

单设备入口 :func:`int8lattice.executor.predict` 要求调用方持有整份
:class:`~int8lattice.plan.Plan`，并在一个进程内按拓扑次序执行全部指令。
现场单台设备放不下完整量化残差图时，本模块把**同一个版本**（同一份编译
结果，以内容指纹标识）切分为若干互不相交的 :class:`Shard`，每台
:class:`Device` 运行时只持有自己承担的指令及其打包算子参数。

协议（与需求逐条对应）：

1. :meth:`DistributedCluster.submit_batch` 确认接收一批输入：所有输入在
   进入算子前按 ``predict`` 的同一套规则量化/校验，归一化后的整数码由
   控制面保留；采集端拿到回执后即可释放自己手里的原始批次。
2. :meth:`DistributedCluster.process_batch` 按输入编号顺序把尚未出结果的
   输入沿拓扑次序交付给各分片设备。每条输入完成后提交一份与
   ``predict`` 同构的 :class:`~int8lattice.result.Prediction`，调用方随时
   可按 ``(批次, 输入编号)`` 查询已确认结果。
3. 处理中的设备退出时，当前输入的尝试整体丢弃、回到待交付状态，批次驱动
   在此停止；接入携带同一版本指纹、同一分片编号的替换设备后，再次调用
   :meth:`DistributedCluster.process_batch` 即从第一条未完成输入继续，
   已确认结果不受影响。
4. 每个节点都由它原有的 ``Instruction.kernel`` 执行，源张量与单设备路径
   完全相同，因此每条完成输入的整数输出和各节点（含 ``input``）实际饱和
   计数与同一版本单设备执行逐值一致。

模块只依赖 Python 标准库；设备边界在本参考实现中是进程内对象边界，另附
无损编解码 :func:`encode_tensor` / :func:`decode_tensor` 与
:class:`WireTransport`，用于模拟跨设备传输。
"""

from __future__ import annotations

import dataclasses
import hashlib
import threading
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from .executor import predict
from .kernel import dispatch
from .plan import Instruction, Plan
from .qparams import Quantization
from .result import Prediction
from .tensor import Tensor, quantize

__all__ = [
    # 版本与指纹
    'Version', 'version_fingerprint', 'version_id_of', 'canonical_fingerprint',
    # 分片与分区
    'Shard', 'Partition', 'build_partition', 'partition_plan',
    'partition_from_groups', 'auto_partition', 'split_plan', 'shard_from_nodes',
    'make_devices', 'devices_for_partition',
    # 设备与故障
    'Device', 'ComputeDevice', 'Worker',
    'DeviceError', 'DeviceLost', 'DeviceExited', 'DeviceCrashed',
    'DeviceUnavailable', 'NoDeviceError', 'VersionMismatch',
    # 批次与结果
    'Batch', 'BatchEntry', 'BatchReceipt', 'BatchProgress',
    'EntryState', 'InputCollector', 'Collector',
    'DistributedError', 'BatchNotFound', 'InputNotFound', 'ResultNotReady',
    # 控制面
    'DistributedCluster', 'Cluster', 'DistributedRuntime',
    'DistributedPredictor', 'InferenceCluster', 'ExecutionCluster',
    'DistributedExecutor', 'MultiDeviceCluster', 'DeviceCluster', 'Fleet',
    'BatchManager', 'DistributedPlan', 'ShardPlan',
    'deploy', 'create_cluster', 'predict_distributed', 'run_distributed',
    # 跨边界编解码
    'encode_tensor', 'decode_tensor', 'WireTransport', 'IdentityTransport',
    # 一致性核对
    'compare_with_single_device', 'exact_equivalence',
]


# ---------------------------------------------------------------------------
# 版本身份：同一份编译结果的内容指纹
# ---------------------------------------------------------------------------

def _canonical(value: Any) -> tuple:
    """把冻结数据结构递归成可稳定 repr 的规范表示。

    只涉及本库的 dataclass / 元组 / 浮点 / 整数 / 字符串；浮点用 ``repr``
    保留最短往返表示，因此同一份 Plan 在不同进程、不同设备上算出的指纹相同。
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return ('@dc', type(value).__module__, type(value).__name__,
                tuple((f.name, _canonical(getattr(value, f.name)))
                      for f in dataclasses.fields(value)))
    if isinstance(value, Mapping):
        return ('@map', tuple(sorted(
            ((_canonical(k), _canonical(v)) for k, v in value.items()),
            key=lambda item: repr(item[0]))))
    if isinstance(value, (tuple, list)):
        return ('@seq', tuple(_canonical(v) for v in value))
    if isinstance(value, bool):
        return ('@bool', bool(value))
    if isinstance(value, float):
        return ('@f', repr(value))
    if isinstance(value, int):
        return ('@i', value)
    if value is None or isinstance(value, str):
        return ('@raw', value)
    raise TypeError(f'cannot fingerprint object of type {type(value)!r}')


def canonical_fingerprint(plan: Plan) -> str:
    """返回整份编译结果（图、输入量化参数、全部指令内核载荷）的 sha256。"""
    digest = hashlib.sha256(repr(_canonical(plan)).encode('utf-8'))
    return digest.hexdigest()


def version_fingerprint(plan: Plan) -> str:
    """:func:`canonical_fingerprint` 的语义化别名。"""
    return canonical_fingerprint(plan)


def version_id_of(plan: Plan) -> str:
    """由内容指纹派生的版本号，如 ``v1a2b3c4d5e6f``。"""
    return 'v' + canonical_fingerprint(plan)[:12]


@dataclass(frozen=True)
class Version:
    """一个编译版本的身份。控制面持有 ``plan``；设备只拿到版本号与指纹。"""

    plan: Plan = field(compare=False, repr=False)
    id: str = ''
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        fingerprint = canonical_fingerprint(self.plan)
        object.__setattr__(self, 'fingerprint', fingerprint)
        if not self.id:
            object.__setattr__(self, 'id', 'v' + fingerprint[:12])

    def matches_plan(self, plan: Plan) -> bool:
        return canonical_fingerprint(plan) == self.fingerprint


# ---------------------------------------------------------------------------
# 错误类型
# ---------------------------------------------------------------------------

class DistributedError(RuntimeError):
    """分布式执行子系统的基础错误。"""


class VersionMismatch(DistributedError):
    """接入设备携带的编译版本与集群版本不是同一份内容。"""


class DeviceError(DistributedError):
    """设备侧执行失败的基类（退出、不可用等）。"""


class DeviceLost(DeviceError):
    """设备在交付过程中退出/崩溃，其上未提交的尝试全部作废。"""


# 语义别名：需求用语为“设备退出”。
DeviceExited = DeviceLost
DeviceCrashed = DeviceLost


class DeviceUnavailable(DeviceError):
    """某个分片当前没有在线设备承接。"""


NoDeviceError = DeviceUnavailable


class BatchNotFound(DistributedError):
    """查询了集群中不存在的批次。"""


class InputNotFound(DistributedError):
    """批次中没有给定输入编号。"""


class ResultNotReady(DistributedError):
    """输入尚未产出已确认结果（仍在待交付/处理中，或其尝试随设备退出丢失）。"""


# ---------------------------------------------------------------------------
# 跨设备张量边界的无损编解码（模拟网络传输；默认进程内直传）
# ---------------------------------------------------------------------------

def encode_tensor(tensor: Tensor) -> dict:
    """把 INT8 张量编码成可跨设备传递的纯数据载荷。"""
    return {
        'values': tuple(int(v) for v in tensor.values),
        'scale': repr(tensor.params.scale),
        'zero': int(tensor.params.zero),
    }


def decode_tensor(payload: Mapping) -> Tensor:
    """:func:`encode_tensor` 的逆操作，量化参数逐值复原。"""
    return Tensor(
        tuple(int(v) for v in payload['values']),
        Quantization(float(payload['scale']), int(payload['zero'])),
    )


class IdentityTransport:
    """进程内边界：直接传递同一个张量对象（默认）。"""

    def send(self, tensor: Tensor) -> Tensor:
        return tensor

    def __call__(self, tensor: Tensor) -> Tensor:
        return self.send(tensor)


def _is_flat_number_vector(values: Sequence[Any]) -> bool:
    """判断一个序列是否本身就是一条数值向量（而非“向量的批次”）。"""
    return bool(values) and all(isinstance(value, (int, float)) for value in values)


class WireTransport:
    """模拟序列化边界：每个跨设备源张量都经过无损编码/解码。"""

    def send(self, tensor: Tensor) -> Tensor:
        return decode_tensor(encode_tensor(tensor))

    def __call__(self, tensor: Tensor) -> Tensor:
        return self.send(tensor)


# ---------------------------------------------------------------------------
# 分片
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Shard:
    """一台设备承担的算子切片：只含分配给该分片的指令（含打包参数）。"""

    id: str
    version_id: str
    version_fingerprint: str
    instructions: tuple[Instruction, ...]
    _by_name: Mapping = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.id or not isinstance(self.id, str):
            raise ValueError('shard id must be a nonempty string')
        if not self.instructions or any(not isinstance(i, Instruction) for i in self.instructions):
            raise ValueError('shard must contain at least one Instruction')
        names = [instruction.name for instruction in self.instructions]
        if len(set(names)) != len(names):
            raise ValueError('shard instructions must have unique names')
        object.__setattr__(self, '_by_name', MappingProxyType({i.name: i for i in self.instructions}))

    @property
    def nodes(self) -> tuple[str, ...]:
        """本切片承担的节点名（保持编译后的拓扑次序）。"""
        return tuple(i.name for i in self.instructions)

    @property
    def held_parameters(self) -> tuple[object, ...]:
        """本切片持有的全部打包算子内核（参数载体），仅供归属审计。"""
        return tuple(i.kernel for i in self.instructions)

    def instruction(self, name: str) -> Instruction:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f'shard {self.id!r} does not own node {name!r}') from None

    def owns(self, name: str) -> bool:
        return name in self._by_name

    def run_node(self, name: str, sources: Sequence[Tensor]) -> tuple[Tensor, int]:
        """执行本切片内的一个节点；计算路径与 ``executor.predict`` 完全相同。"""
        instruction = self.instruction(name)
        return dispatch(instruction.kernel, tuple(sources))


@dataclass(frozen=True)
class Partition:
    """一个版本到若干设备分片的完整划分。"""

    version: Version
    assignment: Mapping[str, str]
    shards: tuple[Shard, ...]
    _shard_by_id: Mapping = field(init=False, compare=False, repr=False)
    _owner: Mapping = field(init=False, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.shards:
            raise ValueError('partition requires at least one shard')
        by_id = {shard.id: shard for shard in self.shards}
        if len(by_id) != len(self.shards):
            raise ValueError('shard ids must be unique')
        object.__setattr__(self, '_shard_by_id', MappingProxyType(by_id))
        object.__setattr__(self, '_owner', MappingProxyType(dict(self.assignment)))

    @property
    def version_id(self) -> str:
        return self.version.id

    @property
    def version_fingerprint(self) -> str:
        return self.version.fingerprint

    @property
    def shard_ids(self) -> tuple[str, ...]:
        return tuple(shard.id for shard in self.shards)

    def shard(self, shard_id: str) -> Shard:
        try:
            return self._shard_by_id[shard_id]
        except KeyError:
            raise KeyError(f'unknown shard {shard_id!r}') from None

    def shard_by_id(self, shard_id: str) -> Shard:
        """``shard`` 的显式别名。"""
        return self.shard(shard_id)

    def owner(self, node_name: str) -> str:
        """返回节点归属的分片编号。"""
        try:
            return self._owner[node_name]
        except KeyError:
            raise KeyError(f'node {node_name!r} is not part of the partition') from None

    def nodes_of(self, shard_id: str) -> tuple[str, ...]:
        return self.shard(shard_id).nodes


def _instruction_index(plan: Plan) -> Mapping[str, Instruction]:
    return MappingProxyType({instruction.name: instruction for instruction in plan.instructions})


def build_partition(plan: Plan, assignment: Mapping[str, str], *,
                    version: Version | None = None) -> Partition:
    """按 ``{节点名: 分片编号}`` 把整份编译结果切分。

    必须覆盖编译发出的全部节点（即到达输出的活跃节点），且不能出现图中
    不存在的节点；每个分片至少含一个节点。分片内指令保持 ``plan`` 中的
    拓扑次序，内核对象原样复用（不重新 lowering，保证数值同一）。
    """
    version = version or Version(plan)
    if not isinstance(assignment, Mapping):
        raise TypeError('assignment must be a mapping of node name to shard id')
    assignment = dict(assignment)
    index = _instruction_index(plan)
    node_names = tuple(index)
    unknown = sorted(set(assignment) - set(node_names))
    if unknown:
        raise ValueError(f'assignment references unknown nodes: {unknown}')
    missing = [name for name in node_names if name not in assignment]
    if missing:
        raise ValueError(f'partition does not cover every compiled node; missing: {missing}')
    bad_ids = [sid for sid in assignment.values() if not isinstance(sid, str) or not sid]
    if bad_ids:
        raise ValueError('shard ids must be nonempty strings')

    groups: dict[str, list[Instruction]] = {}
    for name in node_names:  # 按拓扑次序归集
        groups.setdefault(assignment[name], []).append(index[name])
    shards = tuple(
        Shard(shard_id, version.id, version.fingerprint, tuple(groups[shard_id]))
        for shard_id in dict.fromkeys(assignment.values())
    )
    return Partition(version, MappingProxyType(dict(assignment)), shards)


# 命名别名，贴近不同调用习惯。
partition_plan = build_partition
make_partition = build_partition
split_plan = build_partition


def shard_from_nodes(plan: Plan, node_names: Sequence[str], shard_id: str,
                     *, version: Version | None = None) -> Shard:
    """从完整版本中取出若干节点，构造一台设备专用的分片（不要求覆盖全图）。

    设备由此只持有自己承担的指令与参数；节点名必须都是该版本编译发出的
    活跃节点，且按编译拓扑次序保留。
    """
    version = version or Version(plan)
    names = tuple(node_names)
    if not names or any(not isinstance(name, str) for name in names):
        raise ValueError('shard node names must be a nonempty sequence of strings')
    index = _instruction_index(plan)
    unknown = [name for name in names if name not in index]
    if unknown:
        raise ValueError(f'shard references unknown nodes: {unknown}')
    if len(set(names)) != len(names):
        raise ValueError('shard node names must be unique')
    chosen = tuple(instruction for instruction in plan.instructions
                   if instruction.name in set(names))
    return Shard(str(shard_id), version.id, version.fingerprint, chosen)


def partition_from_groups(plan: Plan, groups: Sequence[tuple[str, Sequence[str]]] | Sequence[Sequence[str]],
                          *, version: Version | None = None) -> Partition:
    """按 ``[(分片编号, (节点名, ...)), ...]`` 形式构造分区。

    也接受 ``[(节点名, ...), ...]``，此时分片编号依次为 ``shard-0``、
    ``shard-1``……
    """
    normalized: list[tuple[str, tuple[str, ...]]] = []
    for position, group in enumerate(groups):
        explicit = (
            isinstance(group, tuple) and len(group) == 2
            and isinstance(group[0], str)
            and isinstance(group[1], Sequence) and not isinstance(group[1], (str, bytes))
        )
        if explicit:
            shard_id, names = group
        else:
            shard_id, names = f'shard-{position}', group
        names = tuple(names)
        if not names or any(not isinstance(n, str) for n in names):
            raise ValueError(f'shard {shard_id!r} must list nonempty node names')
        normalized.append((shard_id, names))
    assignment = {name: shard_id for shard_id, names in normalized for name in names}
    return build_partition(plan, assignment, version=version)


def _instruction_cost(instruction: Instruction) -> int:
    """粗略的算子载荷规模（打包码/偏置/乘子标量个数），用于均衡切分。"""
    kernel = instruction.kernel
    cost = 0
    channels = getattr(kernel, 'channels', None)
    if channels is not None:  # DensePlan
        cost += sum(len(channel.values) for channel in channels)
        cost += len(getattr(kernel, 'bias', ()))
        cost += 2 * len(getattr(kernel, 'scales', ()))
    multipliers = getattr(kernel, 'left', None)
    if multipliers is not None:  # AddPlan: left/right 两个 Multiplier
        cost += 2 + 2
    scale = getattr(kernel, 'scale', None)
    if scale is not None and channels is None and not hasattr(kernel, 'left'):  # ReluPlan
        cost += 2
    return max(cost, 1)


def auto_partition(plan: Plan, device_count: int = 2, *,
                   version: Version | None = None) -> Partition:
    """按拓扑连续段与载荷规模把图均衡切给 ``device_count`` 台设备。

    连续段保证每台设备承担图中的一段（例如残差分支与其后的合并），跨段
    依赖由控制面按拓扑次序交付张量。
    """
    if type(device_count) is not int or device_count < 1:
        raise ValueError('device_count must be a positive integer')
    instructions = tuple(plan.instructions)
    if device_count > len(instructions):
        raise ValueError('device_count cannot exceed the number of compiled nodes')
    costs = [_instruction_cost(i) for i in instructions]
    total = sum(costs)
    target = total / device_count

    segments: list[list[Instruction]] = []
    current: list[Instruction] = []
    current_cost = 0
    remaining_shards = device_count
    for instruction, cost in zip(instructions, costs, strict=True):
        current.append(instruction)
        current_cost += cost
        # 已经达到平均载荷且还能再切时，在此处断段（最后一段自然收尾）。
        if remaining_shards > 1 and current_cost >= target and len(segments) + 1 < device_count:
            segments.append(current)
            current = []
            current_cost = 0
            remaining_shards -= 1
    if current:
        segments.append(current)
    # 若贪心产生的段数少于设备数（载荷极不均衡时），从最长段尾部拆出空段？
    # 这里改为：段数不足时按节点数继续拆分最长段，保证恰好 device_count 个非空分片。
    while len(segments) < device_count:
        longest = max(range(len(segments)), key=lambda idx: len(segments[idx]))
        segment = segments[longest]
        if len(segment) < 2:
            break
        mid = len(segment) // 2
        segments[longest] = segment[:mid]
        segments.insert(longest + 1, segment[mid:])

    groups = [(f'device-{index}', tuple(i.name for i in segment))
              for index, segment in enumerate(segments)]
    return partition_from_groups(plan, groups, version=version)


# ---------------------------------------------------------------------------
# 设备
# ---------------------------------------------------------------------------

class Device:
    """一台现场设备的进程内模型，只持有一个 :class:`Shard`。

    构造方式::

        Device(shard)                              # 由分区得到的分片
        Device(plan, ('main', 'gate'))             # 直接从版本圈定节点
        Device.for_nodes(plan, ['skip', 'output'], device_id='d2')

    生命周期：``exit()/crash()/stop()/kill()`` 标记设备退出，之后执行抛
    :class:`DeviceLost`；``crash_on(...)`` 可注入“处理某条输入的某个节点时
    退出”的确定性故障，用于故障切换演练。
    """

    def __init__(self, shard_or_plan: Shard | Plan, node_names: Sequence[str] | None = None,
                 *, device_id: str | None = None, name: str | None = None,
                 label: str | None = None) -> None:
        if isinstance(shard_or_plan, Shard):
            shard = shard_or_plan
            if node_names is not None and tuple(node_names) != shard.nodes:
                raise ValueError('node_names conflicts with the given shard')
        elif isinstance(shard_or_plan, Plan):
            if not node_names:
                raise ValueError('Device(plan, node_names) requires the nodes this device owns')
            version = Version(shard_or_plan)
            names = tuple(node_names)
            shard_id = str(device_id or label or name or f'device-{names[0]}')
            # 该设备承担的全部节点归入同一个分片；设备只持有这一切片。
            shard = shard_from_nodes(shard_or_plan, names, shard_id, version=version)
        else:
            raise TypeError('Device expects a Shard or a Plan with node names')

        self.shard: Shard = shard
        self.device_id: str = str(device_id or label or name or shard.id)
        self.name: str = label or name or self.device_id
        self._alive = True
        self.exit_reason: str | None = None
        self.crashed = False
        self._fault: dict | None = None
        self.call_log: list[tuple[Any, str]] = []
        self.node_calls: dict[str, int] = {}

    # -- 归属审计 -----------------------------------------------------------
    @property
    def shard_id(self) -> str:
        return self.shard.id

    @property
    def version_id(self) -> str:
        return self.shard.version_id

    @property
    def version_fingerprint(self) -> str:
        return self.shard.version_fingerprint

    @property
    def nodes(self) -> tuple[str, ...]:
        return self.shard.nodes

    @property
    def instructions(self) -> tuple[Instruction, ...]:
        return self.shard.instructions

    @property
    def alive(self) -> bool:
        return self._alive

    def owns(self, node_name: str) -> bool:
        return self.shard.owns(node_name)

    # -- 生命周期 -----------------------------------------------------------
    def exit(self, reason: str = 'device process exited') -> None:
        """标记设备正常退出（之后不可再承接任务）。"""
        self._alive = False
        self.crashed = False
        self.exit_reason = reason

    def crash(self, reason: str = 'device crashed while processing a batch') -> None:
        """标记设备异常退出。"""
        self._alive = False
        self.crashed = True
        self.exit_reason = reason

    # 语义别名
    stop = exit
    kill = crash
    down = crash
    fail = crash
    close = exit

    def restart(self) -> None:
        """同一设备进程重启后重新上线（替换设备通常是新的 Device 实例）。"""
        self._alive = True
        self.crashed = False
        self.exit_reason = None
        self._fault = None

    def crash_on(self, input_id: Any = None, node: str | None = None, *,
                 once: bool = True, reason: str | None = None) -> 'Device':
        """注入确定性退出：处理 ``input_id`` 的 ``node`` 节点时设备退出。

        ``input_id`` 或 ``node`` 为 None 表示通配。默认只触发一次，触发后
        设备进入退出状态。
        """
        self._fault = {
            'input_id': input_id,
            'node': node,
            'once': once,
            'reason': reason or 'device exited mid-batch',
        }
        return self

    def _check_fault(self, input_id: Any, node: str) -> None:
        fault = self._fault
        if fault is None or not self._alive:
            return
        if fault['input_id'] is not None and fault['input_id'] != input_id:
            return
        if fault['node'] is not None and fault['node'] != node:
            return
        if fault['once']:
            self._fault = None
        self._alive = False
        self.crashed = True
        self.exit_reason = fault['reason']
        raise DeviceLost(
            f"device {self.device_id!r} ({self.shard.id}) lost while processing "
            f"input {input_id!r} at node {node!r}: {fault['reason']}")

    # -- 执行 ---------------------------------------------------------------
    def execute_node(self, node_name: str, sources: Sequence[Tensor],
                     *, input_id: Any = None) -> tuple[Tensor, int]:
        """在本设备上执行它承担的一个节点，返回 ``(节点张量, 饱和计数)``。"""
        if not self._alive:
            raise DeviceLost(
                f"device {self.device_id!r} is offline (shard {self.shard.id}): "
                f"{self.exit_reason or 'no reason'}")
        if not self.shard.owns(node_name):
            raise DeviceError(
                f"device {self.device_id!r} received node {node_name!r} outside its shard "
                f"{self.shard.id!r} (owns {self.shard.nodes})")
        self._check_fault(input_id, node_name)
        output, saturation = self.shard.run_node(node_name, sources)
        self.call_log.append((input_id, node_name))
        self.node_calls[node_name] = self.node_calls.get(node_name, 0) + 1
        return output, saturation

    def run_shard(self, context: Mapping[str, Tensor], *, input_id: Any = None
                  ) -> tuple[dict[str, Tensor], dict[str, int]]:
        """执行整个分片（供直接驱动设备的调用方使用）。

        ``context`` 需包含分片各节点的全部源张量（含 ``'input'`` 与跨分片
        来源）；返回本分片产出的节点张量与饱和计数。控制面批次引擎按节点
        逐个路由，以支持任意分区形态下的拓扑交付。
        """
        outputs: dict[str, Tensor] = {}
        counts: dict[str, int] = {}
        local = dict(context)
        for instruction in self.shard.instructions:
            sources = tuple(local[name] for name in instruction.sources)
            output, count = self.execute_node(instruction.name, sources, input_id=input_id)
            outputs[instruction.name] = output
            counts[instruction.name] = count
            local[instruction.name] = output
        return outputs, counts

    # 整分片驱动的常用别名。
    execute_shard = run_shard

    def execute(self, context: Mapping[str, Tensor], *, input_id: Any = None):
        """``run_shard`` 的别名：给定源张量上下文执行本设备承担的全部算子。"""
        return self.run_shard(context, input_id=input_id)

    run = execute
    process = execute

    @classmethod
    def for_nodes(cls, plan: Plan, node_names: Sequence[str], *,
                  device_id: str | None = None) -> 'Device':
        """从完整版本圈定若干节点构造一台只持有这些节点的设备。"""
        return cls(plan, tuple(node_names), device_id=device_id)

    def __repr__(self) -> str:  # pragma: no cover - 调试辅助
        state = 'online' if self._alive else 'exited'
        return f'<Device {self.device_id} shard={self.shard.id} nodes={self.nodes} {state}>'


# 贴近不同命名习惯的设备别名。
ComputeDevice = Device
Worker = Device


def make_devices(partition: Partition, *, id_prefix: str | None = None) -> tuple[Device, ...]:
    """为分区的每个分片创建一台在线设备（设备编号默认等于分片编号）。"""
    devices = []
    for shard in partition.shards:
        device_id = f'{id_prefix}-{shard.id}' if id_prefix else shard.id
        devices.append(Device(shard, device_id=device_id))
    return tuple(devices)


devices_for_partition = make_devices


# ---------------------------------------------------------------------------
# 批次实体
# ---------------------------------------------------------------------------

class EntryState:
    PENDING = 'pending'      # 尚未产出已确认结果（含尝试失败后退回）
    RUNNING = 'running'      # 正在某台设备上交付
    DONE = 'done'            # 结果已提交，可按输入编号查询
    FAILED = 'failed'        # 非设备类错误（通常意味着输入/程序契约问题）


@dataclass
class BatchEntry:
    input_id: Any
    ordinal: int
    source: Tensor                 # 归一化后的输入整数张量（采集端释放后仍保留）
    input_saturation: int          # 输入量化转换的饱和数，与 predict 的 'input' 计数一致
    state: str = EntryState.PENDING
    result: Prediction | None = None
    attempts: int = 0
    last_error: str | None = None

    @property
    def done(self) -> bool:
        return self.state == EntryState.DONE


@dataclass(frozen=True)
class BatchReceipt:
    """批次确认回执：采集端据此释放原始输入。"""

    batch_id: str
    version_id: str
    fingerprint: str
    count: int
    input_ids: tuple[Any, ...]
    status: str = 'accepted'

    def as_dict(self) -> dict:
        return {
            'batch_id': self.batch_id,
            'version_id': self.version_id,
            'fingerprint': self.fingerprint,
            'count': self.count,
            'input_ids': list(self.input_ids),
            'status': self.status,
        }


@dataclass(frozen=True)
class BatchProgress:
    """一次批次驱动的观察结果。"""

    batch_id: str
    version_id: str
    total: int
    completed: int
    pending_ids: tuple[Any, ...]
    attempted: int
    halted: bool
    error: str | None = None

    def as_dict(self) -> dict:
        return {
            'batch_id': self.batch_id,
            'version_id': self.version_id,
            'total': self.total,
            'completed': self.completed,
            'pending_ids': list(self.pending_ids),
            'attempted': self.attempted,
            'halted': self.halted,
            'error': self.error,
        }


class Batch:
    """一个已确认接收的输入批次及其逐输入状态与结果库。"""

    def __init__(self, batch_id: str, version: Version, entries: Sequence[BatchEntry]) -> None:
        self.id = batch_id
        self.version_id = version.id
        self.fingerprint = version.fingerprint
        self.entries: tuple[BatchEntry, ...] = tuple(entries)
        self._by_id = {entry.input_id: entry for entry in self.entries}

    def __len__(self) -> int:
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    @property
    def input_ids(self) -> tuple[Any, ...]:
        return tuple(entry.input_id for entry in self.entries)

    @property
    def completed(self) -> tuple[BatchEntry, ...]:
        return tuple(e for e in self.entries if e.done)

    @property
    def pending_ids(self) -> tuple[Any, ...]:
        return tuple(e.input_id for e in self.entries if not e.done)

    def find(self, key: Any) -> BatchEntry | None:
        """按调用方输入编号查找；整数 key 也解释为提交序号（0 起）。"""
        if key in self._by_id:
            return self._by_id[key]
        if type(key) is int and 0 <= key < len(self.entries):
            return self.entries[key]
        return None

    def result(self, key: Any) -> Prediction:
        entry = self.find(key)
        if entry is None:
            raise InputNotFound(f'batch {self.id!r} has no input {key!r}')
        if entry.result is None:
            raise ResultNotReady(f'input {key!r} in batch {self.id!r} has no confirmed result yet')
        return entry.result

    def predictions(self) -> tuple[Prediction, ...]:
        if any(entry.result is None for entry in self.entries):
            raise ResultNotReady('batch is not fully completed')
        return tuple(entry.result for entry in self.entries)

    def status(self) -> dict:
        return {
            'batch_id': self.id,
            'version_id': self.version_id,
            'total': len(self.entries),
            'completed': sum(e.done for e in self.entries),
            'pending_ids': list(self.pending_ids),
            'states': {str(e.input_id): e.state for e in self.entries},
        }


# ---------------------------------------------------------------------------
# 控制面：集群
# ---------------------------------------------------------------------------

class DistributedCluster:
    """把同一个 :class:`Version` 交给多台 :class:`Device` 共同执行的控制面。

    控制面持有整份编译版本（用于分区与拓扑路由）；每台设备只持有自己的
    :class:`Shard`。调用方通过本类提交批次、驱动交付、按输入编号查询结果，
    并在设备退出后登记同版替换设备、恢复原批。
    """

    def __init__(self, plan: Plan, partition: Partition | None = None, *,
                 assignment: Mapping[str, str] | None = None,
                 devices: Sequence[Device] = (),
                 version: Version | None = None,
                 version_id: str | None = None,
                 transport: Any = None) -> None:
        if partition is not None and assignment is not None:
            raise ValueError('pass either partition or assignment, not both')
        self.plan = plan
        self.version = version or Version(plan, version_id or '')
        if partition is None:
            if assignment is None:
                partition = auto_partition(plan, 2, version=self.version)
            else:
                partition = build_partition(plan, assignment, version=self.version)
        if partition.version.fingerprint != self.version.fingerprint:
            raise VersionMismatch('partition belongs to a different plan version')
        self.partition = partition
        self.transport = transport if transport is not None else IdentityTransport()
        self._lock = threading.RLock()
        self._devices: dict[str, Device] = {}
        self._batches: dict[str, Batch] = {}
        self._auto_batch = 0
        for device in devices:
            self.register(device)

    # -- 设备登记与故障切换 -------------------------------------------------
    def register(self, device: Device) -> Device | None:
        """登记/接入一台设备；校验同版与分片归属，返回被替换的旧设备。"""
        if not isinstance(device, Device):
            raise TypeError('register expects a Device')
        if device.version_fingerprint != self.version.fingerprint:
            raise VersionMismatch(
                f'device {device.device_id!r} carries version fingerprint '
                f'{device.version_fingerprint[:12]} but cluster version is '
                f'{self.version.fingerprint[:12]}')
        if device.shard_id not in self.partition.shard_ids:
            raise ValueError(
                f'device {device.device_id!r} binds unknown shard {device.shard_id!r}; '
                f'known shards: {self.partition.shard_ids}')
        with self._lock:
            previous = self._devices.get(device.shard_id)
            self._devices[device.shard_id] = device
            return previous

    add_device = register
    attach = register
    join = register

    def replace_device(self, replacement: Device, *, old: Device | str | None = None,
                       shard_id: str | None = None) -> Device | None:
        """用同版替换设备接管某个分片；可选地让旧设备正式退出。"""
        sid = shard_id or replacement.shard_id
        with self._lock:
            current = self._devices.get(sid)
            if old is not None:
                old_device = old if isinstance(old, Device) else self._devices.get(old)
                if old_device is not None and self._devices.get(sid) is old_device:
                    old_device.exit(f'replaced by {replacement.device_id} on the same version')
            previous = self.register(replacement)
            return previous if previous is not None else current

    def crash_device(self, key: str, reason: str = 'device exited') -> Device:
        """按设备编号或分片编号令一台已登记设备退出（故障演练）。"""
        with self._lock:
            for device in self._devices.values():
                if device.device_id == key or device.shard_id == key:
                    device.crash(reason)
                    return device
        raise KeyError(f'no registered device matches {key!r}')

    def device(self, shard_id: str) -> Device | None:
        with self._lock:
            return self._devices.get(shard_id)

    @property
    def devices(self) -> tuple[Device, ...]:
        with self._lock:
            return tuple(self._devices[shard.id] for shard in self.partition.shards
                         if shard.id in self._devices)

    # -- 批次接收（确认后采集端可释放原始输入） ------------------------------
    def _normalize(self, sample: Any) -> tuple[Tensor, int]:
        # 与 executor.predict 的入口头部逐行一致，保证 input 饱和计数同规则。
        if isinstance(sample, Tensor):
            if sample.params != self.plan.input_params:
                raise ValueError('input tensor uses different quantization parameters')
            source, clipped = sample, 0
        else:
            source, clipped = quantize(sample, self.plan.input_params)
        if len(source.values) != self.plan.graph.input_width:
            raise ValueError('input tensor width differs from graph input')
        return source, clipped

    def submit_batch(self, batch_id: str | None, inputs: Sequence[Any],
                     *, input_ids: Sequence[Any] | None = None) -> BatchReceipt:
        """确认接收一个批次：归一化全部输入并保存，返回回执。

        ``inputs`` 是一批输入（每个元素是浮点向量或同尺度 INT8 张量）；也
        允许像 :func:`predict` 那样直接传单个向量，此时按单输入批次处理。
        任意输入不合法（非有限、宽度不符、INT8 参数量不一致等）都会在确认
        之前抛出 ``ValueError``，且不会创建批次——与单设备入口的前置拒绝
        契约一致。
        """
        samples = self._coerce_samples(inputs)
        if not samples:
            raise ValueError('batch must contain at least one input')
        if batch_id is None:
            with self._lock:
                self._auto_batch += 1
                batch_id = f'batch-{self._auto_batch}'
        if not isinstance(batch_id, str) or not batch_id:
            raise ValueError('batch id must be a nonempty string')
        ids = tuple(range(len(samples))) if input_ids is None else tuple(input_ids)
        if len(ids) != len(samples):
            raise ValueError('input_ids length must match inputs length')
        if len(set(ids)) != len(ids):
            raise ValueError('input ids must be unique within a batch')

        entries: list[BatchEntry] = []
        for ordinal, (input_id, sample) in enumerate(zip(ids, samples, strict=True)):
            source, clipped = self._normalize(sample)
            entries.append(BatchEntry(input_id=input_id, ordinal=ordinal,
                                      source=source, input_saturation=clipped))
        batch = Batch(batch_id, self.version, entries)
        with self._lock:
            if batch_id in self._batches:
                raise ValueError(f'batch {batch_id!r} already exists')
            self._batches[batch_id] = batch
        return BatchReceipt(batch_id, self.version.id, self.version.fingerprint,
                            len(entries), ids)

    @staticmethod
    def _coerce_samples(inputs: Any) -> tuple[Any, ...]:
        """把入参规整为“样本序列”；单个裸向量自动包成单样本批次。"""
        if isinstance(inputs, Tensor):
            raise ValueError('a batch requires a sequence of inputs; got a single Tensor')
        if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
            raise ValueError('batch inputs must be a sequence of numeric vectors or INT8 tensors')
        samples = tuple(inputs)
        if samples and not isinstance(samples[0], Tensor) and _is_flat_number_vector(samples):
            return (samples,)
        for sample in samples:
            if not isinstance(sample, Tensor) and (
                    isinstance(sample, (str, bytes)) or not isinstance(sample, Sequence)):
                raise ValueError('each batch input must be a numeric vector or an INT8 Tensor')
        return samples

    # 别名
    submit = submit_batch
    ingest = submit_batch
    receive = submit_batch
    accept_batch = submit_batch
    push_batch = submit_batch

    def batch(self, batch_id: str) -> Batch:
        with self._lock:
            batch = self._batches.get(batch_id)
        if batch is None:
            raise BatchNotFound(f'unknown batch {batch_id!r}')
        return batch

    def batch_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._batches)

    # -- 交付驱动 -----------------------------------------------------------
    def _run_entry(self, batch: Batch, entry: BatchEntry) -> Prediction:
        entry.state = EntryState.RUNNING
        entry.attempts += 1
        values: dict[str, Tensor] = {'input': entry.source}
        saturation: dict[str, int] = {'input': entry.input_saturation}
        try:
            for instruction in self.plan.instructions:  # 编译顺序即拓扑顺序
                shard_id = self.partition.owner(instruction.name)
                device = self._devices.get(shard_id)
                if device is None or not device.alive:
                    raise DeviceUnavailable(
                        f'no online device for shard {shard_id!r} '
                        f'(node {instruction.name!r}) in batch {batch.id!r}')
                sources = tuple(self.transport.send(values[name])
                                for name in instruction.sources)
                output, count = device.execute_node(
                    instruction.name, sources, input_id=entry.input_id)
                values[instruction.name] = output
                saturation[instruction.name] = count
            prediction = Prediction(
                values[self.plan.graph.output],
                MappingProxyType(values),
                MappingProxyType(saturation),
            )
        except DeviceError as exc:
            # 设备退出/不可用：本次尝试整体作废，输入回到待交付，等待同版替换。
            entry.state = EntryState.PENDING
            entry.last_error = str(exc)
            raise
        except Exception as exc:  # 契约/算子类意外：标记失败并向上抛出
            entry.state = EntryState.FAILED
            entry.last_error = f'{type(exc).__name__}: {exc}'
            raise
        entry.result = prediction
        entry.state = EntryState.DONE
        entry.last_error = None
        return prediction

    def process_batch(self, batch_id: str, *, max_entries: int | None = None,
                      ) -> BatchProgress:
        """交付一个批次中所有尚未完成的输入。

        遇到设备退出/无可用设备时立即停止本批驱动（当前输入保持 pending），
        返回 ``halted=True`` 的进度；登记同版替换设备后再次调用即可续跑。
        已 DONE 的输入不会重复执行，其结果始终可查。
        """
        if max_entries is not None and (type(max_entries) is not int or max_entries < 0):
            raise ValueError('max_entries must be a nonnegative integer or None')
        batch = self.batch(batch_id)
        attempted = 0
        halted_error: str | None = None
        halted = False
        with self._lock:
            for entry in batch.entries:
                if entry.state == EntryState.DONE:
                    continue
                if max_entries is not None and attempted >= max_entries:
                    break
                attempted += 1
                try:
                    self._run_entry(batch, entry)
                except DeviceError as exc:
                    halted = True
                    halted_error = str(exc)
                    break
            completed = sum(e.done for e in batch.entries)
            pending_ids = tuple(e.input_id for e in batch.entries if not e.done)
        return BatchProgress(batch.id, self.version.id, len(batch.entries),
                             completed, pending_ids, attempted, halted, halted_error)

    run_batch = process_batch
    execute_batch = process_batch
    drain_batch = process_batch

    def process_one(self, batch_id: str) -> BatchProgress:
        """只交付下一条未完成输入（便于逐步演练/观察）。"""
        return self.process_batch(batch_id, max_entries=1)

    def process_all(self) -> tuple[BatchProgress, ...]:
        """依次驱动集群中的全部批次。"""
        return tuple(self.process_batch(batch_id) for batch_id in self.batch_ids())

    def run(self, batch_id: str | None = None, **kwargs: Any) -> BatchProgress | tuple[BatchProgress, ...]:
        """统一驱动入口：给批次号驱动单批，否则驱动全部批次。"""
        if batch_id is None:
            return self.process_all()
        return self.process_batch(batch_id, **kwargs)

    def drain(self, batch_id: str | None = None, **kwargs: Any):
        return self.run(batch_id, **kwargs)

    # -- 结果查询（按输入编号） ---------------------------------------------
    def result(self, batch_id: str, input_id: Any) -> Prediction:
        """返回某批次中某输入编号的已确认结果；未完成则抛 :class:`ResultNotReady`。"""
        return self.batch(batch_id).result(input_id)

    get_result = result
    fetch_result = result
    answer = result

    def predictions(self, batch_id: str) -> tuple[Prediction, ...]:
        """按提交顺序返回整批结果（整批完成后可用）。"""
        return self.batch(batch_id).predictions()

    results = predictions

    def completed_results(self, batch_id: str) -> tuple[tuple[Any, Prediction], ...]:
        """返回 ``(输入编号, 结果)`` 列表，只包含已确认完成的输入。"""
        batch = self.batch(batch_id)
        return tuple((entry.input_id, entry.result) for entry in batch.entries
                     if entry.result is not None)

    def query_result(self, input_id: Any) -> tuple[str, Prediction]:
        """跨批次按输入编号查询唯一已确认结果，返回 ``(批次号, 预测)``。"""
        matches: list[tuple[str, Prediction]] = []
        with self._lock:
            for batch_id, batch in self._batches.items():
                entry = batch.find(input_id)
                if entry is not None and entry.result is not None:
                    matches.append((batch_id, entry.result))
        if not matches:
            raise ResultNotReady(f'no confirmed result for input {input_id!r}')
        if len(matches) > 1:
            raise DistributedError(
                f'input id {input_id!r} is confirmed in multiple batches {[m[0] for m in matches]}; '
                'specify a batch id')
        return matches[0]

    query = query_result

    def status(self, batch_id: str) -> dict:
        return self.batch(batch_id).status()


# 控制面别名。
Cluster = DistributedCluster
DistributedRuntime = DistributedCluster
DistributedPredictor = DistributedCluster
InferenceCluster = DistributedCluster
ExecutionCluster = DistributedCluster
DistributedExecutor = DistributedCluster
MultiDeviceCluster = DistributedCluster
DeviceCluster = DistributedCluster
Fleet = DistributedCluster
BatchManager = DistributedCluster

# 分片即设备侧持有的“分片编译计划”；分区对象即分布式部署计划。
ShardPlan = Shard
DistributedPlan = Partition


# ---------------------------------------------------------------------------
# 采集端：确认接收后释放本端批次
# ---------------------------------------------------------------------------

class InputCollector:
    """采集端助手：把现场输入提交给集群并取得确认回执。

    采集端不保留批次副本——``submit`` 返回后原始输入列表即可释放；集群在
    接收时已完成量化与归一化。
    """

    def __init__(self, cluster: DistributedCluster, name: str = 'collector') -> None:
        self.cluster = cluster
        self.name = name
        self.released_batches = 0
        self.released_inputs = 0
        self.receipts: tuple[BatchReceipt, ...] = ()

    def submit(self, batch_id: str | None, inputs: Sequence[Any],
               *, input_ids: Sequence[Any] | None = None) -> BatchReceipt:
        receipt = self.cluster.submit_batch(batch_id, inputs, input_ids=input_ids)
        # 回执即“已确认接收”：采集端释放这批输入（本对象从不持有 inputs）。
        self.released_batches += 1
        self.released_inputs += receipt.count
        self.receipts = (*self.receipts, receipt)
        return receipt

    collect = submit
    send = submit


Collector = InputCollector


# ---------------------------------------------------------------------------
# 便捷装配与单函数入口
# ---------------------------------------------------------------------------

def create_cluster(plan: Plan, assignment: Mapping[str, str] | None = None, *,
                   device_count: int = 2,
                   devices: Sequence[Device] | None = None,
                   transport: Any = None,
                   version_id: str | None = None) -> DistributedCluster:
    """构造集群并按分区自动接入全部设备（除非显式传入 ``devices``）。"""
    version = Version(plan, version_id or '')
    if assignment is None:
        partition = auto_partition(plan, device_count, version=version)
    else:
        partition = build_partition(plan, assignment, version=version)
    if devices is None:
        devices = make_devices(partition)
    return DistributedCluster(plan, partition, devices=devices,
                               version=version, transport=transport)


deploy = create_cluster


def predict_distributed(plan: Plan, samples: Sequence[Any],
                        assignment: Mapping[str, str] | None = None, *,
                        device_count: int = 2,
                        input_ids: Sequence[Any] | None = None,
                        transport: Any = None) -> tuple[Prediction, ...]:
    """一次性分布式预测的便捷入口（无故障场景）。

    自动分区/装配设备、提交整批、驱动至全部完成，按输入顺序返回与
    :func:`predict` 同构的结果元组。需要演练设备退出/替换时请直接使用
    :class:`DistributedCluster`。
    """
    cluster = create_cluster(plan, assignment, device_count=device_count, transport=transport)
    receipt = cluster.submit_batch('distributed-batch', samples, input_ids=input_ids)
    progress = cluster.process_batch(receipt.batch_id)
    if progress.halted:
        raise DeviceUnavailable(f'distributed batch did not finish: {progress.error}')
    return cluster.predictions(receipt.batch_id)


run_distributed = predict_distributed


# ---------------------------------------------------------------------------
# 一致性核对
# ---------------------------------------------------------------------------

def compare_with_single_device(plan: Plan, samples: Sequence[Any],
                               cluster: DistributedCluster, batch_id: str,
                               input_ids: Sequence[Any] | None = None) -> list[dict]:
    """逐条把集群已确认结果与同版本单设备 :func:`predict` 对拍。

    返回每条输入的整数输出、逐节点饱和计数是否完全一致，以及观察值。
    """
    ids = tuple(range(len(samples))) if input_ids is None else tuple(input_ids)
    report: list[dict] = []
    for ordinal, (input_id, sample) in enumerate(zip(ids, samples, strict=True)):
        expected = predict(plan, sample)
        actual = cluster.result(batch_id, input_id)
        output_match = actual.output.values == expected.output.values
        saturation_match = dict(actual.saturation) == dict(expected.saturation)
        trace_match = dict(actual.trace) == dict(expected.trace)
        report.append({
            'ordinal': ordinal,
            'input_id': input_id,
            'output_match': output_match,
            'saturation_match': saturation_match,
            'trace_match': trace_match,
            'exact_match': output_match and saturation_match and trace_match,
            'integer_output': list(actual.output.values),
            'expected_output': list(expected.output.values),
            'saturation': dict(actual.saturation),
            'expected_saturation': dict(expected.saturation),
        })
    return report


exact_equivalence = compare_with_single_device
