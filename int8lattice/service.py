"""Device-side deployment service: versioned installation, updates and inference.

The service keeps only the index in memory and streams weight codes from the
installed artifact, so resident memory stays bounded regardless of the weight
payload.  Updates are appended as delta sections and committed with an atomic
marker swap; in-flight requests keep reading the immutable base regions of the
version they pinned when accepted.  A journal plus the commit marker let the
service recover a complete version after an interrupted install.
"""
import errno
import hashlib
import os
import struct
import threading
from array import array
from dataclasses import dataclass
from types import MappingProxyType

from .accumulators import dot
from .add import run_add
from .artifact import (OP_ADD, OP_DENSE, OP_RELU, RECORD_BYTES, _CHANNEL_RECORD, _DELTA_HEADER,
                       AlreadyInstalled, BaseMismatch, CorruptPackage, NotInstalled, build_delta,
                       parse_delta, patched_index, read_marker, read_package, read_update_package,
                       version_of_index, write_marker)
from .deploy import InstallReceipt
from .packed import AddPlan, ReluPlan
from .qparams import Quantization
from .relu import run_relu
from .requant import Multiplier, apply
from .saturation import bound
from .tensor import Tensor, quantize

_ARTIFACT = 'artifact.bin'
_JOURNAL = 'journal.bin'
_TEMPS = ('artifact.bin.tmp', 'version.json.tmp')


@dataclass(frozen=True)
class VersionedPrediction:
    version: str
    output: Tensor
    trace: object
    saturation: object
    quantization: object


@dataclass(frozen=True)
class UpdateReceipt:
    base_version: str
    version: str
    channels: tuple
    applied_bytes: int


class _View:
    """An immutable, shareable snapshot of one deployed version."""

    __slots__ = ('version', 'index', 'parsed', 'phys', 'input_params', 'input_width',
                 'output_name', 'quantization', '_formats')

    def __init__(self, version, index, parsed, phys, input_width, output_name):
        self.version = version
        self.index = index
        self.parsed = parsed
        self.phys = phys
        self.input_width = input_width
        self.output_name = output_name
        tensor = parsed.tensors[0]
        self.input_params = Quantization(tensor.scale, tensor.zero)
        self.quantization = MappingProxyType({meta.name: Quantization(meta.scale, meta.zero)
                                              for meta in parsed.tensors})
        self._formats = {}

    def _format(self, bits, length):
        key = (bits, length)
        fmt = self._formats.get(key)
        if fmt is None:
            fmt = f'<{length // (bits // 8)}{"b" if bits == 8 else "h"}'
            self._formats[key] = fmt
        return fmt

    def _dense(self, fd, node, source):
        meta = self.parsed.tensors[node.output_tensor]
        values = []
        base = self.parsed.records_offset + node.first_channel * RECORD_BYTES
        codes_in, zero = source.values, source.params.zero
        for channel in range(node.channel_count):
            bits, _, bias, mantissa, shift, length, _ = _CHANNEL_RECORD.unpack_from(
                self.index, base + channel * RECORD_BYTES)
            raw = os.pread(fd, length, self.phys[node.first_channel + channel])
            codes = struct.unpack(self._format(bits, length), raw)
            accumulator = dot(codes_in, zero, codes, bias)
            values.append(apply(((accumulator, Multiplier(mantissa, shift)),)) + meta.zero)
        result, saturated = bound(values)
        return Tensor(result, Quantization(meta.scale, meta.zero)), saturated

    def execute(self, fd, sample):
        if isinstance(sample, Tensor):
            if sample.params != self.input_params:
                raise ValueError('input tensor uses different quantization parameters')
            source, clipped = sample, 0
        else:
            source, clipped = quantize(sample, self.input_params)
        if len(source.values) != self.input_width:
            raise ValueError('input tensor width differs from graph input')
        values, saturation = {'input': source}, {'input': clipped}
        for node in self.parsed.nodes:
            meta = self.parsed.tensors[node.output_tensor]
            if node.op == OP_DENSE:
                output, count = self._dense(fd, node, values[self.parsed.tensors[node.sources[0]].name])
            elif node.op == OP_ADD:
                mantissa_l, shift_l, mantissa_r, shift_r = node.params
                plan = AddPlan(Quantization(meta.scale, meta.zero),
                               Multiplier(mantissa_l, shift_l), Multiplier(mantissa_r, shift_r))
                output, count = run_add(plan, values[self.parsed.tensors[node.sources[0]].name],
                                        values[self.parsed.tensors[node.sources[1]].name])
            else:
                mantissa, shift = node.params
                plan = ReluPlan(Quantization(meta.scale, meta.zero), Multiplier(mantissa, shift))
                output, count = run_relu(plan, values[self.parsed.tensors[node.sources[0]].name])
            values[meta.name], saturation[meta.name] = output, count
        return VersionedPrediction(self.version, values[self.output_name], MappingProxyType(values),
                                   MappingProxyType(saturation), self.quantization)


class DeployService:
    """Serves one installed artifact with incremental, recoverable updates."""

    def __init__(self, directory, *, verify_codes=True):
        self._directory = os.fspath(directory)
        os.makedirs(self._directory, exist_ok=True)
        self._lock = threading.Lock()
        self._update_lock = threading.Lock()
        self._fd = None
        self._current = None
        self._marker = None
        self._recover()
        if self._marker is not None:
            self._fd = os.open(self._artifact_path(), os.O_RDONLY)
            try:
                self._current = self._load_view(verify_codes)
            except Exception:
                os.close(self._fd)
                self._fd = None
                raise

    def _artifact_path(self):
        return os.path.join(self._directory, _ARTIFACT)

    def _journal_path(self):
        return os.path.join(self._directory, _JOURNAL)

    def _recover(self):
        for name in _TEMPS:
            try:
                os.remove(os.path.join(self._directory, name))
            except FileNotFoundError:
                pass
        self._marker = read_marker(self._directory)
        journal = self._journal_path()
        if self._marker is None:
            # An interrupted initial install leaves no complete version behind.
            for path in (self._artifact_path(), journal):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
            return
        size = os.path.getsize(self._artifact_path()) if os.path.exists(self._artifact_path()) else -1
        if size < 0 or size < self._marker['file_length']:
            raise CorruptPackage('installed artifact is missing or truncated')
        if size > self._marker['file_length']:
            with open(self._artifact_path(), 'r+b') as artifact:
                artifact.truncate(self._marker['file_length'])
                artifact.flush()
                os.fsync(artifact.fileno())
        try:
            with open(journal, 'rb') as stream:
                raw = stream.read()
        except FileNotFoundError:
            return
        try:
            delta = parse_delta(raw)
        except CorruptPackage:
            os.remove(journal)
            return
        if delta.target_version == self._marker['version']:
            os.remove(journal)
            return
        if delta.base_version != self._marker['version']:
            os.remove(journal)
            return
        # The update was journaled but never committed: roll forward to a
        # complete version by appending the delta and committing its marker.
        with open(self._artifact_path(), 'r+b') as artifact:
            artifact.seek(self._marker['file_length'])
            artifact.write(raw)
            artifact.flush()
            os.fsync(artifact.fileno())
        write_marker(self._directory, delta.target_version, self._marker['file_length'] + len(raw))
        os.remove(journal)
        self._marker = read_marker(self._directory)

    def _load_view(self, verify_codes):
        size = os.path.getsize(self._artifact_path())
        info = read_package(self._fd, size, verify_codes=False, allow_appended=True)
        index = info.index
        parsed = info.parsed
        phys = array('Q', info.layout)
        version = info.header.version
        position = info.header.file_length
        limit = self._marker['file_length']
        while position < limit:
            raw = os.pread(self._fd, _DELTA_HEADER.size, position)
            if len(raw) < _DELTA_HEADER.size:
                raise CorruptPackage('delta section is truncated')
            magic, fmt, total, count, base, target = _DELTA_HEADER.unpack(raw)
            if total <= 0 or position + total > limit:
                raise CorruptPackage('delta section overruns the committed length')
            body = os.pread(self._fd, total, position)
            if len(body) != total:
                raise CorruptPackage('delta section is truncated')
            delta = parse_delta(body)
            if delta.base_version != version:
                raise CorruptPackage('delta chain does not match the installed version')
            self._check_channels(parsed, delta.channels)
            index = patched_index(index, parsed, delta.channels)
            for channel, offset in zip(delta.channels, delta.offsets, strict=True):
                node = parsed.nodes[channel.node]
                phys[node.first_channel + channel.channel] = position + offset
            version = delta.target_version
            position += total
        if position != limit or version != self._marker['version']:
            raise CorruptPackage('installed state does not match the commit marker')
        view = _View(version, index, parsed, phys, info.header.input_width,
                     parsed.tensors[info.header.output_tensor].name)
        if verify_codes:
            self._verify_view_codes(view)
        return view

    def _verify_view_codes(self, view):
        for number in range(len(view.phys)):
            record = _CHANNEL_RECORD.unpack_from(view.index, view.parsed.records_offset + number * RECORD_BYTES)
            raw = os.pread(self._fd, record[5], view.phys[number])
            if len(raw) != record[5] or hashlib.sha256(raw).digest()[:8] != record[6]:
                raise CorruptPackage('installed weight codes do not match their hash')

    @staticmethod
    def _check_channels(parsed, channels):
        for channel in channels:
            if channel.node >= len(parsed.nodes):
                raise CorruptPackage('update refers to an unknown node')
            node = parsed.nodes[channel.node]
            if node.op != OP_DENSE:
                raise CorruptPackage('update refers to a non-dense node')
            if channel.channel >= node.channel_count:
                raise CorruptPackage('update refers to an unknown channel')
            if len(channel.codes) != node.width * (channel.bits // 8):
                raise CorruptPackage('update weight codes do not match the channel width')

    @property
    def version(self):
        view = self._current
        return None if view is None else view.version

    def _acquire_view(self):
        with self._lock:
            if self._current is None:
                raise NotInstalled('no artifact is installed in the service directory')
            return self._current

    def _execute_on(self, view, sample):
        return view.execute(self._fd, sample)

    def predict(self, sample):
        """Run inference on the version in effect when the request is accepted."""
        return self._acquire_view().execute(self._fd, sample)

    def install(self, package_path):
        """Install an initial package, moving it into the service directory."""
        with self._update_lock:
            if self._marker is not None:
                raise AlreadyInstalled('service directory already holds an installed artifact')
            with open(package_path, 'rb') as stream:
                info = read_package(stream.fileno(), os.path.getsize(package_path))
            try:
                os.replace(package_path, self._artifact_path())
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                self._copy_across_filesystems(package_path)
            write_marker(self._directory, info.header.version, info.header.file_length)
            self._marker = read_marker(self._directory)
            self._fd = os.open(self._artifact_path(), os.O_RDONLY)
            self._current = self._load_view(verify_codes=False)
            return InstallReceipt(info.header.version, info.header.file_length,
                                  info.header.payload_bytes, info.header.node_count,
                                  info.header.channel_count)

    def _copy_across_filesystems(self, package_path):
        temporary = self._artifact_path() + '.tmp'
        with open(package_path, 'rb') as source, open(temporary, 'wb') as target:
            while True:
                chunk = source.read(1 << 20)
                if not chunk:
                    break
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temporary, self._artifact_path())
        os.remove(package_path)

    def update(self, package_path):
        """Apply an incremental update package to the installed artifact."""
        with self._update_lock:
            view = self._acquire_view()
            package = read_update_package(package_path)
            if package.base_version != view.version:
                raise BaseMismatch('update package targets a different base version')
            self._check_channels(view.parsed, package.channels)
            index = patched_index(view.index, view.parsed, package.channels)
            target = version_of_index(index)
            if target != package.target_version:
                raise CorruptPackage('patched state does not match the packaged target version')
            delta = build_delta(package)
            with open(self._journal_path(), 'wb') as journal:
                journal.write(delta)
                journal.flush()
                os.fsync(journal.fileno())
            position = self._marker['file_length']
            with open(self._artifact_path(), 'r+b') as artifact:
                artifact.seek(position)
                artifact.write(delta)
                artifact.flush()
                os.fsync(artifact.fileno())
            write_marker(self._directory, target, position + len(delta))
            self._marker = read_marker(self._directory)
            os.remove(self._journal_path())
            phys = array('Q', view.phys)
            for channel, offset in zip(package.channels, parse_delta(delta).offsets, strict=True):
                node = view.parsed.nodes[channel.node]
                phys[node.first_channel + channel.channel] = position + offset
            updated = _View(target, index, view.parsed, phys, view.input_width, view.output_name)
            with self._lock:
                self._current = updated
            names = tuple((view.parsed.tensors[view.parsed.nodes[channel.node].output_tensor].name,
                           channel.channel) for channel in package.channels)
            return UpdateReceipt(package.base_version, target, names, len(delta))

    def close(self):
        with self._lock:
            if self._fd is not None:
                os.close(self._fd)
                self._fd = None
            self._current = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
