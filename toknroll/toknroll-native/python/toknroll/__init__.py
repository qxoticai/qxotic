"""Token-perfect LLM tokenization from Python, over libtoknroll.

    import toknroll

    tokenizer = toknroll.load("Qwen/Qwen3-0.6B")        # tokenizer.json from the hub, metadata only
    ids = tokenizer.encode("Hello, world!")              # array('i', [9707, 11, 1879, 0])
    tokenizer.decode(ids)                                # 'Hello, world!'
    tokenizer.count_tokens(text)                         # the budget, without the list
    tokenizer.encode_batch(texts)                        # one call, the texts spread over every core
    tokenizer.encode("<|im_end|>", specials=True)        # spelled special tokens stay whole
    tokenizer.decode_bytes(ids)                          # the tokens' bytes, even half a character
    tokenizer.vocabulary_size, tokenizer.token(0), tokenizer.id("<|im_end|>")

`load` takes a tokenizer.json or the directory holding one, a GGUF file, or a hub reference
(`owner/repo`, `owner/repo:QUANT` for a GGUF's header, `modelscope.cn/owner/repo` for the other
hub); remote sources fetch metadata only, never weights, and a URL is refused; the error shows the
reference to use instead. A `Tokenizer` never changes, so it may be shared between threads, and it
pickles as its source. Errors are `ToknrollError` subclasses.

Ids are `array('i')`, four bytes each and nothing boxed: slice it, iterate it, `len` it, or hand
it to numpy with `numpy.frombuffer(ids, dtype=numpy.int32)` without a copy. `decode` reads a writable,
contiguous int32 buffer in place and copies anything else once, so `decode(encode(text))` copies
nothing in either direction.
"""
from __future__ import annotations

import ctypes as C
import operator
import errno
import os
import threading
from array import array
from collections.abc import Iterable
from enum import IntFlag
from itertools import accumulate, pairwise
from typing import Any

from . import _native as N

__all__ = ["load", "configure", "Tokenizer", "TokenFlags", "ToknrollError", "InvalidArgument", "NotFound", "Unsupported"]
__version__ = "0.4.0"  # the toknroll release the library was built from; make check-version keeps the four spellings equal
# built from $Format:%H$


class TokenFlags(IntFlag):
    """A token's flags: bit n is GGUF token type n, exactly one of these six today; higher bits
    are reserved. CONTROL, USER_DEFINED and UNKNOWN are the special tokens, the ones `specials=True` matches."""

    NORMAL = 1 << 1
    UNKNOWN = 1 << 2
    CONTROL = 1 << 3
    USER_DEFINED = 1 << 4
    UNUSED = 1 << 5
    BYTE = 1 << 6


class ToknrollError(Exception):
    """A failure in libtoknroll; `.code` is the TOKNROLL_E* code."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code

    def __str__(self) -> str:
        return self.args[0]  # the library's message, whatever an OSError subclass would make of errno and filename

    def __reduce__(self):
        return (type(self), (self.args[0], self.code))  # pickled with its code: a worker's error reaches the parent


class InvalidArgument(ToknrollError, ValueError):
    """A bad argument: an id outside the vocabulary, a malformed source."""


class NotFound(ToknrollError, FileNotFoundError):
    """A file, repository or token that does not exist."""


class Unsupported(ToknrollError, ValueError):
    """A valid tokenizer toknroll does not implement: WordPiece, Unigram, a pre-tokenizer it has no code for."""


def _error(lib: C.CDLL, code: int | None = None) -> ToknrollError:
    """The calling thread's last error; the code is read from the library when the call returned none."""
    box = C.c_int32()
    text = lib.toknroll_last_error(C.byref(box))
    message = text.decode("utf-8", "replace") if text else ""
    code = box.value if code is None else code
    return {N.EINVAL: InvalidArgument, N.ENOTFOUND: NotFound, N.EUNSUPPORTED: Unsupported}.get(code, ToknrollError)(message, code)


def _check(lib: C.CDLL, rc: int) -> int:
    if rc < 0:
        raise _error(lib, rc)
    return rc


def _text(value: object, what: str) -> bytes:
    if not isinstance(value, str):
        raise TypeError(f"{what}: expected str, got {type(value).__name__}")
    try:
        return value.encode()
    except UnicodeEncodeError as e:  # a lone surrogate: no UTF-8 spells it, so no tokenizer reads it
        raise ValueError(f"{what}: {e}") from None


def _cstring(value: object, what: str) -> bytes:
    """A C string: a text without NUL, which would end it early and load the prefix."""
    data = _text(value, what)
    if b"\0" in data:
        raise ValueError(f"{what}: embedded null byte")
    return data


def _id(value: Any, what: str) -> int:
    """A token id as the C API takes it: any `__index__` int in range(2**31), else OverflowError, as HF and tiktoken raise."""
    try:
        value = operator.index(value)
    except TypeError:
        raise TypeError(f"{what}: expected an int id, got {type(value).__name__}") from None
    if not 0 <= value < 2**31:
        raise OverflowError(f"{what}: id {value} not in range(2**31)")
    return value


def _ids(value, what: str) -> tuple[object, int, int]:
    """(owner, address, count) of int32 ids: a writable int32 buffer in place, anything else copied once.
    The owner is a buffer export, so the ids cannot move while the call reads them: a resize raises."""
    if isinstance(value, array) and value.itemsize == 4 and value.typecode in ("i", "l"):
        return memoryview(value), value.buffer_info()[0], len(value)  # the view is the export; the address is the array's
    try:
        view = memoryview(value)
    except TypeError:
        view = None  # an iterable of int
    if view is not None:
        if view.format in ("i", "l") and view.itemsize == 4 and view.ndim == 1 and view.c_contiguous and not view.readonly:
            raw = (C.c_char * view.nbytes).from_buffer(view)
            return raw, C.addressof(raw), view.nbytes // 4
        if view.format in ("B", "b", "c"):
            raise TypeError(f"{what}: bytes are ambiguous as ids; pass an array('i') or an int32 view")
        try:
            value = view.tolist()  # twice as fast as iterating a numpy int64 array
        except NotImplementedError:  # tolist knows native formats only: a ctypes or big-endian array iterates as ints below
            pass
    try:
        ids = array("i", value)
    except TypeError:
        raise TypeError(f"{what}: expected int32 ids") from None
    except OverflowError as e:
        raise OverflowError(f"{what}: {e}") from None
    return ids, ids.buffer_info()[0], len(ids)


_KEPT = 1 << 16  # output up to this many bytes goes to its thread's own buffer
_threads = threading.local()


def _out(capacity: int) -> tuple[C.Array, memoryview]:
    """A buffer of at least `capacity` bytes and a byte view of it: the thread's own when that is enough."""
    if capacity > _KEPT:
        out = C.create_string_buffer(capacity)
        return out, memoryview(out).cast("B")
    try:
        return _threads.out
    except AttributeError:
        out = C.create_string_buffer(_KEPT)
        _threads.out = out, memoryview(out).cast("B")
        return _threads.out


def _filled(call, guess: int) -> memoryview:
    """The bytes `call(out, capacity)` writes, which returns their full size: a second pass when they do
    not fit. A view of a buffer the thread's next call may reuse, so copy it out at once."""
    out, view = _out(guess)
    n = call(out, len(view))
    if n >= len(view):
        out, view = _out(n + 1)
        call(out, len(view))
    return view[:n]


class Tokenizer:
    """A loaded tokenizer: `load()` makes one. Immutable, so shareable between threads.

    Closed by `close()`, a `with` block or garbage collection. The handle belongs to the library
    that made it: libtoknroll, or libjinfer for a model's tokenizer.
    """

    __slots__ = ("_h", "_source", "_lib", "_lock", "__weakref__")
    _h: int | None  # None once closed
    _source: str
    _lib: C.CDLL
    _lock: threading.Lock

    def __init__(self, *args, **kwargs):
        # a wrapper over a handle another owns would free it under its owner: _wrap makes the only one
        raise TypeError("Tokenizer: use toknroll.load()")

    @property
    def _handle(self) -> int:
        if self._h is None:
            raise ValueError("the tokenizer is closed")
        return self._h

    @property
    def source(self) -> str:
        """What `load()` was given: a path or a hub reference."""
        return self._source

    @property
    def vocabulary_size(self) -> int:
        """How many ids the vocabulary has; every id from `encode` is below it."""
        return _check(self._lib, self._lib.toknroll_vocabulary_size(self._handle))

    def encode(self, text: str, *, specials: bool = False) -> array[int]:
        """The text's token ids, an `array('i')`. Special tokens spelled in the text are plain
        text unless `specials=True`, which keeps them whole."""
        lib, data = self._lib, _text(text, "encode")
        # prose runs about four bytes a token: one pass almost always, a second when it does not
        capacity = len(data) // 2 + 16
        out = array("i", bytes(4 * capacity))
        n = _check(lib, lib.toknroll_encode(self._handle, data, len(data), bool(specials), out.buffer_info()[0], capacity))
        if n > capacity:
            out = array("i", bytes(4 * n))
            _check(lib, lib.toknroll_encode(self._handle, data, len(data), bool(specials), out.buffer_info()[0], n))
        del out[n:]
        return out

    def count_tokens(self, text: str, *, specials: bool = False) -> int:
        """`len(encode(text))` without building the list."""
        data = _text(text, "count_tokens")
        return _check(self._lib, self._lib.toknroll_encode(self._handle, data, len(data), bool(specials), None, 0))

    def encode_batch(self, texts: Iterable[str], *, specials: bool = False) -> list[array[int]]:
        """`encode` over many texts in one call; the library spreads them over the cores."""
        if isinstance(texts, str):  # a str iterates as its characters: a text given as a batch
            raise TypeError("encode_batch takes a sequence of texts; encode takes one")
        lib, handle = self._lib, self._handle
        data = [_text(text, f"encode_batch[{i}]") for i, text in enumerate(texts)]
        count = len(data)
        joined = b"".join(data)  # the texts travel as one buffer, text i at text_offsets[i:i + 2]
        text_offsets = array("q", accumulate(map(len, data), initial=0))
        offsets = array("i", bytes(4 * (count + 1)))
        capacity = len(joined) // 2 + 16 * count
        out = array("i", bytes(4 * capacity))
        n = _check(lib, lib.toknroll_encode_batch(handle, joined, text_offsets.buffer_info()[0], count, bool(specials),
                                                  out.buffer_info()[0], capacity, offsets.buffer_info()[0]))
        if n > capacity:
            out = array("i", bytes(4 * n))
            _check(lib, lib.toknroll_encode_batch(handle, joined, text_offsets.buffer_info()[0], count, bool(specials),
                                                  out.buffer_info()[0], n, offsets.buffer_info()[0]))
        return [out[start:end] for start, end in pairwise(offsets)]

    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        """The tokens' bytes: UTF-8, except where a token holds part of a character. A writable,
        contiguous int32 buffer, an `array('i')` or a numpy array, is read in place."""
        return bytes(self._decoded(ids, "decode_bytes"))

    def decode(self, ids: Iterable[int], *, errors: str = "replace") -> str:
        """The text. A token holding part of a character decodes per `errors`, as in tiktoken."""
        return str(self._decoded(ids, "decode"), "utf-8", errors)

    def _decoded(self, ids, what: str) -> memoryview:
        lib, handle = self._lib, self._handle
        owner, address, count = _ids(ids, what)  # owner keeps the ids alive through the calls
        # a token is a few bytes: one pass almost always
        return _filled(lambda out, capacity: _check(lib, lib.toknroll_decode(handle, address, count, 0, out, capacity, None)),
                       8 * count + 16)

    def token(self, id: int) -> str | None:
        """The spelling of an id; None when the vocabulary has no such id."""
        lib, handle, id = self._lib, self._handle, _id(id, "token")
        try:  # spellings are short: one pass almost always
            return str(_filled(lambda out, capacity: _check(lib, lib.toknroll_token(handle, id, out, capacity)), 64), "utf-8")
        except NotFound:
            return None

    def token_flags(self, id: int) -> TokenFlags | None:
        """An id's `TokenFlags`; None when the vocabulary has no such id."""
        rc = self._lib.toknroll_token_flags(self._handle, _id(id, "token_flags"))
        return None if rc == N.ENOTFOUND else TokenFlags(_check(self._lib, rc))

    def id(self, token: str) -> int | None:
        """The id of a spelling; None when the vocabulary has no such token."""
        data = _text(token, "id")
        rc = self._lib.toknroll_id(self._handle, data, len(data))
        return None if rc == N.ENOTFOUND else _check(self._lib, rc)

    def close(self) -> None:
        """Frees the tokenizer; idempotent. Every other method is refused afterwards. Close it
        when no other thread is using it, as with a file."""
        lock = getattr(self, "_lock", None)
        if lock is not None:
            with lock:
                handle, self._h = getattr(self, "_h", None), None
        else:
            handle, self._h = getattr(self, "_h", None), None
        if handle is not None:
            self._lib.toknroll_tokenizer_free(handle)

    def __enter__(self):
        self._handle  # raises when closed, as every call does
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown: the library may already be gone
            pass

    def __reduce__(self):
        self._handle  # raises when closed, as every call does
        return (load, (self._source,))  # pickling, copying, multiprocessing: the other side loads the source

    def __repr__(self) -> str:
        if self._h is None:
            return "Tokenizer(closed)"
        return f"Tokenizer({self._source!r}, vocabulary_size={self.vocabulary_size})"


def configure(*options: str) -> None:
    """Runtime options as on a java command line, once and before the library's first use:
    `"-Dtoknroll.gguf.pre.my-model=alias:qwen2"` names a pre-tokenizer, `"-Dtoknroll.cache.root=..."`
    moves the hub cache, `"-XX:MaxHeapSize=512m"` caps the heap. A later call is refused, a rejected
    option fails this one, and `TOKNROLL_OPTIONS` in the environment overrides what is given here. This
    configures libtoknroll: a tokenizer served by libjinfer (`model.tokenizer`) takes the same `-Dtoknroll.*`
    options through `jinfer.configure` and `JINFER_OPTIONS`."""
    data = (C.c_char_p * len(options))(*(_cstring(option, "configure") for option in options))
    lib = N.library()
    _check(lib, lib.toknroll_configure(data, len(options)))


def load(source: str | os.PathLike) -> Tokenizer:
    """A tokenizer from a tokenizer.json or its directory, a GGUF file, or `owner/repo[:QUANT]`
    on a hub. Remote sources fetch tokenizer metadata only, never weights, and cache it on disk. A URL
    is refused; the error shows the reference to use instead."""
    text = os.fspath(source)  # anything else is fspath's TypeError; bytes reach _cstring's
    if os.path.exists(text):
        text = os.path.abspath(text)  # the source outlives the working directory: pickling, repr
    lib = N.library()
    handle = lib.toknroll_tokenizer_load(_cstring(text, "load"))
    if not handle:
        error = _error(lib)
        if text not in error.args[0]:  # a load error names its source, as open names its file
            error = type(error)(f"{text}: {error.args[0]}", error.code)
        if isinstance(error, NotFound):  # the FileNotFoundError it is: errno and filename set, as open's
            error.errno, error.filename = errno.ENOENT, text
        raise error
    return _wrap(handle, text, lib)


def _wrap(handle: int, source: str, lib: C.CDLL) -> Tokenizer:
    """load's, and libjinfer's for a model's tokenizer: the one Tokenizer over a new handle, which it frees."""
    t = object.__new__(Tokenizer)
    t._h, t._source, t._lib, t._lock = handle, source, lib, threading.Lock()
    return t
