"""Schema 2 recording ZIP. Original path/metadata and full-file SHA live in the manifest.

Whole files share a digest-addressed member. A protected JSON member uses bounded literal
and canonical base64-PNG records. References resolve only to a PNG in the original inventory.
"""
import base64
import binascii
from collections import defaultdict, OrderedDict
import hashlib
import io
import json
from pathlib import PurePosixPath
import re
import shutil
import struct
import zipfile


ARCHIVE = 'recordings-images.zip'
FORMAT = 'rax-recording-images-v2'
CHUNK = 1024*1024
MAX_RECORD = 4*CHUNK
CACHE_BYTES = 16*CHUNK
PNG = b'\x89PNG\r\n\x1a\n'
FIELD = re.compile(rb'"data"\s*:\s*"(iVBORw0KGgo[A-Za-z0-9+/]*={0,2})"')
LENGTH = struct.Struct('>I')
IMAGE_HEADER = struct.Struct('>I32s32s')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def protected(name):
    parts = PurePosixPath(name).parts
    return name == 'mcp.jsonl' or (len(parts) >= 6 and parts[:2] == ('published','runs') and
                                   parts[3] == 'calls' and parts[-1] == 'response.json')


def source_map(entries):
    by_digest = defaultdict(list)
    pngs = {}
    for name, row in entries.items():
        if row[0] != 'file':
            continue
        by_digest[row[4]].append(name)
        if name.endswith('.png'):
            pngs[row[4]] = row[3]
    return by_digest, pngs


def inventory_stamp(manifest):
    # Bind original metadata as well as reference counts to the independently hashed archive.
    values = {key:manifest[key] for key in ('schema','format','identity','roots','entries','image_fields')}
    raw = json.dumps(values, sort_keys=True, separators=(',',':')).encode()
    return hashlib.sha256(raw).hexdigest().encode()


def encode(src, dst, pngs, stats):
    literal = bytearray()

    def flush():
        if literal:
            dst.write(b'L' + LENGTH.pack(len(literal)))
            dst.write(literal)
            literal.clear()

    def keep(data):
        literal.extend(data)
        if len(literal) >= CHUNK:
            flush()

    # One unusually large/malformed JSON line is copied as literal chunks. A huge
    # newline-free source (in particular mcp.jsonl) never turns into an unbounded read.
    while data := src.readline(MAX_RECORD + 1):
        if len(data) > MAX_RECORD:
            while True:
                keep(data)
                if data.endswith(b'\n'):
                    break
                data = src.readline(CHUNK)
                if not data:
                    break
            continue
        pos = 0
        for match in FIELD.finditer(data):
            start, end = match.span(1)
            if end-start < 128:
                continue
            encoded = match[1]
            try:
                decoded = base64.b64decode(encoded, validate=True)
            except binascii.Error:
                continue
            if not decoded.startswith(PNG):
                continue
            raw_sha = hashlib.sha256(decoded)
            if pngs.get(raw_sha.hexdigest()) != len(decoded) or base64.b64encode(decoded) != encoded:
                continue
            keep(data[pos:start])
            flush()
            dst.write(b'I' + IMAGE_HEADER.pack(len(encoded), raw_sha.digest(), hashlib.sha256(encoded).digest()))
            stats['count'] += 1
            stats['base64_bytes'] += len(encoded)
            pos = end
        keep(data[pos:])
    flush()


def write(image, manifest, source):
    groups, pngs = source_map(manifest['entries'])
    stats = manifest['image_fields']
    with zipfile.ZipFile(image, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
        for digest, names in groups.items():
            is_recipe = all(protected(name) for name in names)
            member = ('recipes/' if is_recipe else 'blobs/') + digest
            # PNG streams are already compressed and directly seekable via the ZIP directory.
            if digest in pngs:
                member = zipfile.ZipInfo(member)
            with source(names[0]).open('rb') as inp, archive.open(member, 'w', force_zip64=True) as output:
                if is_recipe:
                    encode(inp, output, pngs, stats)
                else:
                    shutil.copyfileobj(inp, output, CHUNK)
        archive.writestr('inventory.sha256', inventory_stamp(manifest))


def read_exact(stream, n):
    data = stream.read(n)
    require(len(data) == n, 'Incomplete image archive record')
    return data


class Images:
    """Reads verified raw PNG members by digest; caches only a fixed byte budget of encoded data."""
    def __init__(self, archive, pngs):
        self.archive, self.pngs = archive, pngs
        self.cache = OrderedDict()
        self.size = 0

    def get(self, digest):
        if digest in self.cache:
            self.cache.move_to_end(digest)
            return self.cache[digest]
        size = self.pngs.get(digest)
        require(size is not None and size <= MAX_RECORD, 'Unknown or oversized PNG reference')
        info = self.archive.getinfo('blobs/'+digest)
        require(info.file_size == size, 'PNG reference size mismatch')
        with self.archive.open(info) as stream:
            raw = read_exact(stream, size)
        require(raw.startswith(PNG) and hashlib.sha256(raw).hexdigest() == digest,'PNG reference digest mismatch')
        value = base64.b64encode(raw)
        while self.cache and self.size + len(value) > CACHE_BYTES:
            self.size -= len(self.cache.popitem(last=False)[1])
        if len(value) <= CACHE_BYTES:
            self.cache[digest] = value
            self.size += len(value)
        return value


def decoded_chunks(stream, is_recipe, images, stats):
    if not is_recipe:
        while block := stream.read(CHUNK):
            yield block
        return
    while tag := stream.read(1):
        if tag == b'L':
            length, = LENGTH.unpack(read_exact(stream, LENGTH.size))
            require(0 < length <= MAX_RECORD + CHUNK + 1, 'Invalid literal length')
            while length:
                block = read_exact(stream, min(CHUNK, length))
                length -= len(block)
                yield block
        elif tag == b'I':
            size, png_hash, field_hash = IMAGE_HEADER.unpack(read_exact(stream, IMAGE_HEADER.size))
            field = images.get(png_hash.hex())
            require(128 <= size <= MAX_RECORD and len(field) == size and hashlib.sha256(field).digest() == field_hash,
                    'Restored base64 field size or SHA-256 mismatch')
            stats['count'] += 1
            stats['base64_bytes'] += size
            yield field
        else:
            raise ValueError('Unknown image archive record type')


def checked_chunks(chunks, expected_size, expected_digest):
    total = 0
    digest = hashlib.sha256()
    for chunk in chunks:
        total += len(chunk)
        require(total <= expected_size, 'Decoded recording exceeds original size')
        digest.update(chunk)
        yield chunk
    require(total == expected_size and digest.hexdigest() == expected_digest, 'Decoded recording size or SHA-256 mismatch')


class ChunkReader(io.RawIOBase):
    def __init__(self, chunks):
        self.chunks = iter(chunks)
        self.pending = memoryview(b'')

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.pending:
            self.pending = memoryview(next(self.chunks, b''))
        count = min(len(buffer), len(self.pending))
        buffer[:count] = self.pending[:count]
        self.pending = self.pending[count:]
        return count


def verify(image, manifest, restore=None):
    require(manifest['format'] == FORMAT, 'Unknown recording image format')
    entries = manifest['entries']
    groups, pngs = source_map(entries)
    stats = {'count':0, 'base64_bytes':0}
    expected = {('recipes/' if all(protected(n) for n in names) else 'blobs/') + h:h for h,names in groups.items()}
    with zipfile.ZipFile(image) as archive:
        names = archive.namelist()
        require(all(i.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED) and not (i.flag_bits & 1)
                    for i in archive.infolist()), 'Unsupported or encrypted image archive member')
        require(len(names) == len(expected)+1 and set(names) == set(expected)|{'inventory.sha256'},
                'Missing, duplicate or unexpected ZIP members')
        info = archive.getinfo('inventory.sha256')
        require(info.file_size == 64 and archive.read(info) == inventory_stamp(manifest), 'Unbound image archive inventory')
        images = Images(archive, pngs)
        if restore:
            for name in sorted((n for n,row in entries.items() if row[0]=='dir'), key=lambda n:len(PurePosixPath(n).parts)):
                restore(name, entries[name], None, None)
        for member,h in expected.items():
            first, *duplicates = groups[h]
            row = entries[first]
            require(all(entries[n][3:] == row[3:] for n in duplicates),'File reference metadata mismatch')
            info = archive.getinfo(member)
            recipe = member.startswith('recipes/')
            if not recipe:
                require(info.file_size == row[3], 'ZIP blob size mismatch')
            with archive.open(info) as source:
                chunks = checked_chunks(decoded_chunks(source, recipe, images, stats),row[3],h)
                with io.BufferedReader(ChunkReader(chunks)) as data:
                    if restore:
                        restore(first,row,data,None)
                    while data.read(CHUNK):
                        pass  # Also verifies a retained file when restore skips writing it.
            if restore:
                for name in duplicates:
                    restore(name,entries[name],None,first)
    require(stats == manifest['image_fields'], 'Incomplete protected image field coverage')
