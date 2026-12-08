"""Binary deployment artifact format for compiled integer plans.

An initial package holds everything a device needs to serve a compiled plan:
the graph topology, per-tensor activation quantization parameters, per-channel
weight codes with their bit width, scale, packed bias and integer rescale
multiplier.  An update package carries replacement channel records for a small
number of fully connected output channels and is applied to an installed
artifact as an appended delta section.  The version of a deployed state is the
SHA-256 of its canonical index, so the device and the packaging host always
agree on which state a package produces.
"""
import hashlib
import json
import os
import struct
from dataclasses import dataclass

MAGIC_PACKAGE = b'I8LP'
MAGIC_UPDATE = b'I8LU'
MAGIC_DELTA = b'I8LD'
FORMAT_VERSION = 1
MAX_UPDATE_CHANNELS = 8
BIAS_MIN = -(1 << 63)
BIAS_MAX = (1 << 63) - 1

OP_DENSE = 0
OP_ADD = 1
OP_RELU = 2

_HEADER = struct.Struct('<4s6I6Q32s20x')
HEADER_BYTES = _HEADER.size
_CHANNEL_RECORD = struct.Struct('<BdqqiI8s')
RECORD_BYTES = _CHANNEL_RECORD.size
_UPDATE_HEADER = struct.Struct('<4sII32s32sQ32s12x')
_UPDATE_PREFIX = struct.Struct('<II')
_DELTA_HEADER = struct.Struct('<4sIQI32s32s')
_DELTA_PREFIX = struct.Struct('<IIQ')
_TENSOR_COUNT = struct.Struct('<I')
_NAME_LENGTH = struct.Struct('<H')
_TENSOR_PARAMS = struct.Struct('<di')
_NODE_PREFIX = struct.Struct('<IBB')
_INDEX = struct.Struct('<I')
_DENSE_META = struct.Struct('<II')
_ADD_META = struct.Struct('<qqii')
_RELU_META = struct.Struct('<qi')

MAX_UPDATE_PACKAGE_BYTES = 4 * 1024 * 1024
_LIMIT_NODES = 1 << 16
_LIMIT_CHANNELS = 1 << 24
_LIMIT_TENSORS = 1 << 16
_LIMIT_NAME = 1024
_LIMIT_SOURCES = 64
_LIMIT_CODES = 1 << 22


class DeployError(Exception):
    """Base class for deployment failures."""


class CorruptPackage(DeployError):
    """A package, artifact or journal failed integrity validation."""


class BaseMismatch(DeployError):
    """An update package targets a different base version than installed."""


class NotInstalled(DeployError):
    """The service directory holds no installed artifact."""


class AlreadyInstalled(DeployError):
    """The service directory already holds an installed artifact."""


@dataclass(frozen=True)
class TensorMeta:
    name: str
    scale: float
    zero: int


@dataclass(frozen=True)
class NodeMeta:
    output_tensor: int
    op: int
    sources: tuple
    width: int
    first_channel: int
    channel_count: int
    params: tuple


@dataclass(frozen=True)
class ParsedIndex:
    tensors: tuple
    nodes: tuple
    records_offset: int


@dataclass(frozen=True)
class ChannelData:
    node: int
    channel: int
    bits: int
    scale: float
    bias: int
    mantissa: int
    shift: int
    codes: bytes


@dataclass(frozen=True)
class PackageSummary:
    version: str
    package_bytes: int
    payload_bytes: int
    nodes: int
    channels: int


@dataclass(frozen=True)
class PackageHeader:
    node_count: int
    channel_count: int
    input_width: int
    output_tensor: int
    index_offset: int
    index_length: int
    layout_offset: int
    data_offset: int
    file_length: int
    payload_bytes: int
    version: str


@dataclass(frozen=True)
class PackageInfo:
    header: PackageHeader
    index: bytes
    parsed: ParsedIndex
    layout: tuple


@dataclass(frozen=True)
class UpdatePackage:
    base_version: str
    target_version: str
    channels: tuple
    package_bytes: int


@dataclass(frozen=True)
class DeltaSection:
    base_version: str
    target_version: str
    channels: tuple
    offsets: tuple
    section_bytes: int


def version_of_index(index):
    return hashlib.sha256(index).hexdigest()


def check_bias_range(bias):
    if type(bias) is not int or not BIAS_MIN <= bias <= BIAS_MAX:
        raise ValueError('packed bias exceeds the signed 64-bit device limit')


def _check_channel_fields(bits, scale, bias, mantissa, shift, codes):
    if bits not in (8, 16):
        raise ValueError('weight precision must specify 8 or 16 bits per output channel')
    check_bias_range(bias)
    if type(mantissa) is not int or not 0 < mantissa <= BIAS_MAX:
        raise ValueError('rescale mantissa must be a positive signed 64-bit integer')
    if type(shift) is not int or not -(1 << 31) <= shift < 1 << 31:
        raise ValueError('rescale shift must fit a signed 32-bit integer')
    unit = bits // 8
    if not codes or len(codes) % unit or len(codes) > _LIMIT_CODES:
        raise ValueError('weight codes must be a nonempty whole number of packed values')


def pack_record(bits, scale, bias, mantissa, shift, codes):
    return _CHANNEL_RECORD.pack(bits, scale, bias, mantissa, shift, len(codes),
                                hashlib.sha256(codes).digest()[:8])


def build_index(tensors, nodes, records):
    out = bytearray()
    out += _TENSOR_COUNT.pack(len(tensors))
    for tensor in tensors:
        name = tensor.name.encode('utf-8')
        if not name or len(name) > _LIMIT_NAME:
            raise ValueError('tensor names must be nonempty and bounded')
        out += _NAME_LENGTH.pack(len(name)) + name + _TENSOR_PARAMS.pack(tensor.scale, tensor.zero)
    for node in nodes:
        out += _NODE_PREFIX.pack(node.output_tensor, node.op, len(node.sources))
        for source in node.sources:
            out += _INDEX.pack(source)
        out += _INDEX.pack(node.width)
        if node.op == OP_DENSE:
            out += _DENSE_META.pack(node.first_channel, node.channel_count)
        elif node.op == OP_ADD:
            out += _ADD_META.pack(*node.params)
        else:
            out += _RELU_META.pack(*node.params)
    out += records
    return bytes(out)


def parse_index(index, node_count):
    try:
        pos = 0
        (tensor_count,) = _TENSOR_COUNT.unpack_from(index, pos)
        pos += _TENSOR_COUNT.size
        if not 0 < tensor_count <= _LIMIT_TENSORS:
            raise CorruptPackage('tensor count is outside the supported range')
        tensors = []
        for _ in range(tensor_count):
            (length,) = _NAME_LENGTH.unpack_from(index, pos)
            pos += _NAME_LENGTH.size
            if not 0 < length <= _LIMIT_NAME or pos + length + _TENSOR_PARAMS.size > len(index):
                raise CorruptPackage('tensor name is truncated')
            name = bytes(index[pos:pos + length]).decode('utf-8')
            pos += length
            scale, zero = _TENSOR_PARAMS.unpack_from(index, pos)
            pos += _TENSOR_PARAMS.size
            tensors.append(TensorMeta(name, scale, zero))
        if not 0 < node_count <= _LIMIT_NODES:
            raise CorruptPackage('node count is outside the supported range')
        nodes = []
        for _ in range(node_count):
            output_tensor, op, source_count = _NODE_PREFIX.unpack_from(index, pos)
            pos += _NODE_PREFIX.size
            if op not in (OP_DENSE, OP_ADD, OP_RELU):
                raise CorruptPackage('unknown operator kind in index')
            if not 0 < source_count <= _LIMIT_SOURCES:
                raise CorruptPackage('source count is outside the supported range')
            sources = []
            for _ in range(source_count):
                (source,) = _INDEX.unpack_from(index, pos)
                pos += _INDEX.size
                sources.append(source)
            (width,) = _INDEX.unpack_from(index, pos)
            pos += _INDEX.size
            if not 0 < width:
                raise CorruptPackage('node width must be positive')
            if op == OP_DENSE:
                first_channel, channel_count = _DENSE_META.unpack_from(index, pos)
                pos += _DENSE_META.size
                params = ()
            elif op == OP_ADD:
                params = _ADD_META.unpack_from(index, pos)
                pos += _ADD_META.size
                first_channel = channel_count = 0
            else:
                params = _RELU_META.unpack_from(index, pos)
                pos += _RELU_META.size
                first_channel = channel_count = 0
            nodes.append(NodeMeta(output_tensor, op, tuple(sources), width, first_channel, channel_count, params))
    except struct.error as exc:
        raise CorruptPackage('index section is truncated') from exc
    except UnicodeDecodeError as exc:
        raise CorruptPackage('tensor name is not valid UTF-8') from exc
    parsed = ParsedIndex(tuple(tensors), tuple(nodes), pos)
    _validate_parsed(parsed, len(index))
    return parsed


def _validate_parsed(parsed, index_length):
    tensors, nodes = parsed.tensors, parsed.nodes
    total_channels = 0
    for node in nodes:
        if not 0 < node.output_tensor < len(tensors):
            raise CorruptPackage('node output tensor is out of range')
        if any(source >= len(tensors) for source in node.sources):
            raise CorruptPackage('node source tensor is out of range')
        expected = 1 if node.op in (OP_DENSE, OP_RELU) else 2
        if len(node.sources) != expected:
            raise CorruptPackage('operator arity does not match its kind')
        if node.op == OP_DENSE:
            if not 0 < node.channel_count <= _LIMIT_CHANNELS:
                raise CorruptPackage('channel count is outside the supported range')
            if node.first_channel != total_channels:
                raise CorruptPackage('dense channels must be packed in node order')
            total_channels += node.channel_count
    if total_channels > _LIMIT_CHANNELS:
        raise CorruptPackage('channel count is outside the supported range')
    if parsed.records_offset + total_channels * RECORD_BYTES != index_length:
        raise CorruptPackage('index section length does not match its records')
    return total_channels


def write_package(path, *, input_width, tensors, nodes, channel_stream, output_tensor):
    """Write an initial package, streaming weight codes straight to disk."""
    records = bytearray()
    lengths = []
    payload = 0
    for bits, scale, bias, mantissa, shift, codes in channel_stream():
        _check_channel_fields(bits, scale, bias, mantissa, shift, codes)
        records += pack_record(bits, scale, bias, mantissa, shift, codes)
        lengths.append(len(codes))
        payload += len(codes)
    index = build_index(tensors, nodes, bytes(records))
    version = version_of_index(index)
    layout_offset = HEADER_BYTES + len(index)
    data_offset = layout_offset + 8 * len(lengths)
    offsets = []
    position = data_offset
    for length in lengths:
        offsets.append(position)
        position += length
    file_length = position
    header = _HEADER.pack(MAGIC_PACKAGE, FORMAT_VERSION, HEADER_BYTES, len(nodes), len(lengths),
                          input_width, output_tensor, HEADER_BYTES, len(index), layout_offset,
                          data_offset, file_length, payload, bytes.fromhex(version))
    temporary = path + '.tmp'
    with open(temporary, 'wb') as stream:
        stream.write(header)
        stream.write(index)
        for offset in offsets:
            stream.write(struct.pack('<Q', offset))
        for bits, scale, bias, mantissa, shift, codes in channel_stream():
            stream.write(codes)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _fsync_directory(os.path.dirname(os.path.abspath(path)))
    return PackageSummary(version, file_length, payload, len(nodes), len(lengths))


def read_header(raw):
    if len(raw) < HEADER_BYTES:
        raise CorruptPackage('package header is truncated')
    try:
        (magic, fmt, header_bytes, node_count, channel_count, input_width, output_tensor,
         index_offset, index_length, layout_offset, data_offset, file_length, payload,
         digest) = _HEADER.unpack(raw[:HEADER_BYTES])
    except struct.error as exc:
        raise CorruptPackage('package header is truncated') from exc
    if magic != MAGIC_PACKAGE or fmt != FORMAT_VERSION or header_bytes != HEADER_BYTES:
        raise CorruptPackage('not a supported initial package')
    if not 0 < node_count <= _LIMIT_NODES or channel_count > _LIMIT_CHANNELS or not 0 < input_width:
        raise CorruptPackage('package header counts are outside the supported range')
    if not (HEADER_BYTES <= index_offset and 0 < index_length and index_offset + index_length <= layout_offset
            and layout_offset + 8 * channel_count <= data_offset <= file_length
            and data_offset + payload == file_length):
        raise CorruptPackage('package section offsets are inconsistent')
    return PackageHeader(node_count, channel_count, input_width, output_tensor, index_offset,
                         index_length, layout_offset, data_offset, file_length, payload, digest.hex())


def _read_exact(fd, length, offset, what):
    raw = os.pread(fd, length, offset)
    if len(raw) != length:
        raise CorruptPackage(f'{what} is truncated')
    return raw


def read_package(fd, file_size, verify_codes=True, allow_appended=False):
    """Read and validate an initial package or installed artifact base."""
    header = read_header(_read_exact(fd, HEADER_BYTES, 0, 'package header'))
    if file_size < header.file_length or (file_size > header.file_length and not allow_appended):
        raise CorruptPackage('package size does not match its header')
    index = _read_exact(fd, header.index_length, header.index_offset, 'index section')
    if version_of_index(index) != header.version:
        raise CorruptPackage('index does not match the packaged version')
    parsed = parse_index(index, header.node_count)
    if channel_total(parsed) != header.channel_count:
        raise CorruptPackage('channel count does not match the index')
    layout = struct.unpack(f'<{header.channel_count}Q',
                           _read_exact(fd, 8 * header.channel_count, header.layout_offset, 'layout table'))
    position = header.data_offset
    for number, offset in enumerate(layout):
        record = _CHANNEL_RECORD.unpack_from(index, parsed.records_offset + number * RECORD_BYTES)
        if offset != position or offset + record[5] > header.file_length:
            raise CorruptPackage('weight codes lie outside the data section')
        position = offset + record[5]
    if position != header.file_length:
        raise CorruptPackage('data section does not fill the package')
    if verify_codes:
        _verify_code_hashes(fd, index, parsed, header.channel_count, layout)
    return PackageInfo(header, index, parsed, layout)


def channel_total(parsed):
    return sum(node.channel_count for node in parsed.nodes)


def _verify_code_hashes(fd, index, parsed, channel_count, layout):
    for number in range(channel_count):
        record = _CHANNEL_RECORD.unpack_from(index, parsed.records_offset + number * RECORD_BYTES)
        codes = _read_exact(fd, record[5], layout[number], 'weight codes')
        if hashlib.sha256(codes).digest()[:8] != record[6]:
            raise CorruptPackage('weight codes do not match their packaged hash')


def patched_index(index, parsed, channels):
    """Return the canonical index with the given channel records replaced."""
    buffer = bytearray(index)
    for channel in channels:
        node = parsed.nodes[channel.node]
        offset = parsed.records_offset + (node.first_channel + channel.channel) * RECORD_BYTES
        buffer[offset:offset + RECORD_BYTES] = pack_record(
            channel.bits, channel.scale, channel.bias, channel.mantissa, channel.shift, channel.codes)
    return bytes(buffer)


def write_update_package(path, *, base_version, target_version, channels):
    channels = tuple(channels)
    if not 0 < len(channels) <= MAX_UPDATE_CHANNELS:
        raise ValueError('an update package must touch between 1 and 8 channels')
    body = bytearray()
    for channel in channels:
        _check_channel_fields(channel.bits, channel.scale, channel.bias,
                              channel.mantissa, channel.shift, channel.codes)
        body += _UPDATE_PREFIX.pack(channel.node, channel.channel)
        body += pack_record(channel.bits, channel.scale, channel.bias,
                            channel.mantissa, channel.shift, channel.codes)
        body += channel.codes
    header = _UPDATE_HEADER.pack(MAGIC_UPDATE, FORMAT_VERSION, len(channels),
                                 bytes.fromhex(base_version), bytes.fromhex(target_version),
                                 len(body), hashlib.sha256(body).digest())
    temporary = path + '.tmp'
    with open(temporary, 'wb') as stream:
        stream.write(header)
        stream.write(body)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    _fsync_directory(os.path.dirname(os.path.abspath(path)))
    return _UPDATE_HEADER.size + len(body)


def read_update_package(path):
    size = os.path.getsize(path)
    if size > MAX_UPDATE_PACKAGE_BYTES:
        raise CorruptPackage('update package exceeds the size limit')
    with open(path, 'rb') as stream:
        raw = stream.read()
    if len(raw) < _UPDATE_HEADER.size:
        raise CorruptPackage('update package header is truncated')
    try:
        magic, fmt, count, base, target, body_length, body_hash = _UPDATE_HEADER.unpack(raw[:_UPDATE_HEADER.size])
    except struct.error as exc:
        raise CorruptPackage('update package header is truncated') from exc
    if magic != MAGIC_UPDATE or fmt != FORMAT_VERSION:
        raise CorruptPackage('not a supported update package')
    if not 0 < count <= MAX_UPDATE_CHANNELS:
        raise CorruptPackage('update package channel count is outside the supported range')
    body = raw[_UPDATE_HEADER.size:]
    if len(body) != body_length or hashlib.sha256(body).digest() != body_hash:
        raise CorruptPackage('update package body does not match its checksum')
    channels = []
    pos = 0
    for _ in range(count):
        if pos + _UPDATE_PREFIX.size + RECORD_BYTES > len(body):
            raise CorruptPackage('update package body is truncated')
        node, channel = _UPDATE_PREFIX.unpack_from(body, pos)
        pos += _UPDATE_PREFIX.size
        bits, scale, bias, mantissa, shift, length, digest = _CHANNEL_RECORD.unpack_from(body, pos)
        pos += RECORD_BYTES
        if bits not in (8, 16) or not 0 < length <= _LIMIT_CODES or length % (bits // 8):
            raise CorruptPackage('update package holds invalid weight codes')
        if pos + length > len(body):
            raise CorruptPackage('update package body is truncated')
        codes = body[pos:pos + length]
        pos += length
        if hashlib.sha256(codes).digest()[:8] != digest:
            raise CorruptPackage('update package weight codes do not match their hash')
        channels.append(ChannelData(node, channel, bits, scale, bias, mantissa, shift, bytes(codes)))
    if pos != len(body):
        raise CorruptPackage('update package holds trailing bytes')
    return UpdatePackage(base.hex(), target.hex(), tuple(channels), len(raw))


def build_delta(update):
    """Serialize an update as the delta section appended to the artifact.

    Code offsets are relative to the start of the section; the device adds the
    append position to obtain physical offsets.
    """
    records = bytearray()
    codes = bytearray()
    position = _DELTA_HEADER.size + len(update.channels) * (_DELTA_PREFIX.size + RECORD_BYTES)
    offsets = []
    for channel in update.channels:
        offsets.append(position)
        records += _DELTA_PREFIX.pack(channel.node, channel.channel, position)
        records += pack_record(channel.bits, channel.scale, channel.bias,
                               channel.mantissa, channel.shift, channel.codes)
        codes += channel.codes
        position += len(channel.codes)
    total = _DELTA_HEADER.size + len(records) + len(codes)
    header = _DELTA_HEADER.pack(MAGIC_DELTA, FORMAT_VERSION, total, len(update.channels),
                                bytes.fromhex(update.base_version), bytes.fromhex(update.target_version))
    return header + bytes(records) + bytes(codes)


def parse_delta(raw):
    if len(raw) < _DELTA_HEADER.size:
        raise CorruptPackage('delta section is truncated')
    try:
        magic, fmt, total, count, base, target = _DELTA_HEADER.unpack(raw[:_DELTA_HEADER.size])
    except struct.error as exc:
        raise CorruptPackage('delta section is truncated') from exc
    if magic != MAGIC_DELTA or fmt != FORMAT_VERSION:
        raise CorruptPackage('not a supported delta section')
    if total != len(raw) or not 0 < count <= MAX_UPDATE_CHANNELS:
        raise CorruptPackage('delta section length or channel count is invalid')
    channels = []
    offsets = []
    pos = _DELTA_HEADER.size
    records_end = pos + count * (_DELTA_PREFIX.size + RECORD_BYTES)
    if records_end > len(raw):
        raise CorruptPackage('delta section is truncated')
    entries = []
    for _ in range(count):
        node, channel, offset = _DELTA_PREFIX.unpack_from(raw, pos)
        pos += _DELTA_PREFIX.size
        record = _CHANNEL_RECORD.unpack_from(raw, pos)
        pos += RECORD_BYTES
        entries.append((node, channel, offset, record))
    position = records_end
    for node, channel, offset, record in entries:
        bits, scale, bias, mantissa, shift, length, digest = record
        if bits not in (8, 16) or not 0 < length <= _LIMIT_CODES or length % (bits // 8):
            raise CorruptPackage('delta section holds invalid weight codes')
        if offset != position or offset + length > len(raw):
            raise CorruptPackage('delta weight codes lie outside the section')
        position = offset + length
        codes = raw[offset:offset + length]
        if hashlib.sha256(codes).digest()[:8] != digest:
            raise CorruptPackage('delta weight codes do not match their hash')
        channels.append(ChannelData(node, channel, bits, scale, bias, mantissa, shift, bytes(codes)))
        offsets.append(offset)
    if position != len(raw):
        raise CorruptPackage('delta section holds trailing bytes')
    return DeltaSection(base.hex(), target.hex(), tuple(channels), tuple(offsets), total)


def write_marker(directory, version, file_length):
    payload = json.dumps({'format': FORMAT_VERSION, 'version': version,
                          'file_length': file_length}, sort_keys=True).encode('utf-8')
    temporary = os.path.join(directory, 'version.json.tmp')
    with open(temporary, 'wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, os.path.join(directory, 'version.json'))
    _fsync_directory(directory)


def read_marker(directory):
    try:
        with open(os.path.join(directory, 'version.json'), 'rb') as stream:
            raw = stream.read()
    except FileNotFoundError:
        return None
    try:
        marker = json.loads(raw.decode('utf-8'))
    except (ValueError, UnicodeDecodeError) as exc:
        raise CorruptPackage('commit marker is unreadable') from exc
    if (not isinstance(marker, dict) or marker.get('format') != FORMAT_VERSION
            or not isinstance(marker.get('version'), str) or len(marker['version']) != 64
            or type(marker.get('file_length')) is not int or marker['file_length'] < 0):
        raise CorruptPackage('commit marker is invalid')
    return marker


def _fsync_directory(path):
    fd = os.open(path or '.', os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
