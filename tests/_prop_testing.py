"""Zero-dependency property-based testing micro-framework with counterexample shrinking.

Uses strictly Python stdlib + NumPy (zero Hypothesis / PyTorch / JAX imports) so it can
be imported safely in lightweight CPU-only environments without modifying pyproject.toml.
"""

from __future__ import annotations

import functools
import inspect
import math
import os
import random
import struct
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, Generic, TypeVar

import numpy as np

T = TypeVar("T")
U = TypeVar("U")

_DEFAULT_SEED = 20261226


class _AssumptionFailed(Exception):
    """Internal control-flow signal raised by ``assume(False)``."""


def assume(condition: bool) -> None:
    """Discard the current randomized trial if ``condition`` is False."""
    if not condition:
        raise _AssumptionFailed()


def _effective_trials(default_trials: int) -> int:
    raw = os.environ.get("PROP_TRIALS", "").strip()
    if raw:
        try:
            val = int(raw)
            if val >= 1:
                return val
        except ValueError:
            pass
    return max(1, int(default_trials))


class Strategy(Generic[T]):
    """Base composable strategy supporting deterministic seeded drawing and shrinking."""

    def draw(self, rng: random.Random) -> T:
        raise NotImplementedError

    def shrink(self, value: T) -> Iterator[T]:
        del value
        return iter(())

    def map(self, fn: Callable[[T], U]) -> Strategy[U]:
        return _MappedStrategy(self, fn)

    def filter(self, pred: Callable[[T], bool], *, max_attempts: int = 100) -> Strategy[T]:
        return _FilteredStrategy(self, pred, max_attempts=max_attempts)


class _JustStrategy(Strategy[T]):
    def __init__(self, value: T) -> None:
        self._value = value

    def draw(self, rng: random.Random) -> T:
        del rng
        return self._value


class _MappedStrategy(Strategy[U]):
    def __init__(self, base: Strategy[Any], fn: Callable[[Any], U]) -> None:
        self._base = base
        self._fn = fn

    def draw(self, rng: random.Random) -> U:
        return self._fn(self._base.draw(rng))


class _FilteredStrategy(Strategy[T]):
    def __init__(
        self,
        base: Strategy[T],
        pred: Callable[[T], bool],
        *,
        max_attempts: int = 100,
    ) -> None:
        self._base = base
        self._pred = pred
        self._max_attempts = max_attempts

    def draw(self, rng: random.Random) -> T:
        for _ in range(self._max_attempts):
            val = self._base.draw(rng)
            if self._pred(val):
                return val
        raise _AssumptionFailed("filter exceeded max_attempts")

    def shrink(self, value: T) -> Iterator[T]:
        for cand in self._base.shrink(value):
            if self._pred(cand):
                yield cand


class _BoolStrategy(Strategy[bool]):
    def draw(self, rng: random.Random) -> bool:
        return bool(rng.getrandbits(1))

    def shrink(self, value: bool) -> Iterator[bool]:
        if value:
            yield False


class _IntStrategy(Strategy[int]):
    def __init__(
        self,
        min_value: int,
        max_value: int,
        *,
        special: Sequence[int] = (),
    ) -> None:
        if min_value > max_value:
            raise ValueError(f"min_value ({min_value}) > max_value ({max_value})")
        self._lo = int(min_value)
        self._hi = int(max_value)
        edge_pool = [self._lo, self._hi, 0, 1, -1, 2, -2, *special]
        self._edges = tuple(dict.fromkeys(v for v in edge_pool if self._lo <= v <= self._hi))

    def draw(self, rng: random.Random) -> int:
        if self._lo == self._hi:
            return self._lo
        if self._edges and rng.random() < 0.25:
            return int(rng.choice(self._edges))
        return rng.randint(self._lo, self._hi)

    def shrink(self, value: int) -> Iterator[int]:
        target = (
            0
            if self._lo <= 0 <= self._hi
            else (self._lo if abs(self._lo) <= abs(self._hi) else self._hi)
        )
        if value == target:
            return
        seen = {value}
        yield target
        seen.add(target)
        diff = value - target
        step = diff
        while abs(step) > 1:
            step = int(step / 2)
            cand = value - step
            if self._lo <= cand <= self._hi and cand not in seen:
                seen.add(cand)
                yield cand
        cand = value - (1 if diff > 0 else -1)
        if self._lo <= cand <= self._hi and cand not in seen:
            yield cand


def _make_neg_nan(width: int) -> float:
    if width == 32:
        return float(np.uint32(0xFFC00000).view(np.float32))
    return struct.unpack("<d", struct.pack("<Q", 0xFFF8000000000000))[0]


def _make_pos_nan(width: int) -> float:
    if width == 32:
        return float(np.uint32(0x7FC00000).view(np.float32))
    return float("nan")


class _FloatStrategy(Strategy[float]):
    def __init__(
        self,
        min_value: float = -1e6,
        max_value: float = 1e6,
        *,
        allow_nan: bool = False,
        allow_infinity: bool = False,
        allow_subnormal: bool = True,
        allow_neg_zero: bool = True,
        special: Sequence[float] = (),
        width: int = 64,
    ) -> None:
        if not (math.isnan(min_value) or math.isnan(max_value)) and min_value > max_value:
            raise ValueError(f"min_value ({min_value}) > max_value ({max_value})")
        self._lo = float(min_value)
        self._hi = float(max_value)
        self._allow_nan = bool(allow_nan)
        self._allow_inf = bool(allow_infinity)
        self._width = 32 if width == 32 else 64

        edges: list[float] = [self._lo, self._hi]
        for v in (0.0, 1.0, -1.0, 0.5, -0.5, 1e-7, -1e-7, 1e-4, -1e-4):
            if self._lo <= v <= self._hi:
                edges.append(v)
        if allow_neg_zero and self._lo <= 0.0 <= self._hi:
            edges.append(-0.0)
        if allow_subnormal:
            sub = float(np.float32(1e-40)) if self._width == 32 else 1e-310
            for v in (sub, -sub):
                if self._lo <= v <= self._hi:
                    edges.append(v)
        for v in special:
            fv = float(v)
            if math.isnan(fv):
                if self._allow_nan:
                    edges.append(fv)
            elif math.isinf(fv):
                if self._allow_inf:
                    edges.append(fv)
            elif self._lo <= fv <= self._hi:
                edges.append(fv)
        if self._allow_inf:
            edges.extend((float("inf"), float("-inf")))
        if self._allow_nan:
            edges.extend((_make_pos_nan(self._width), _make_neg_nan(self._width)))
        self._edges = tuple(edges)

    def _cast(self, val: float) -> float:
        return float(np.float32(val)) if self._width == 32 else float(val)

    def draw(self, rng: random.Random) -> float:
        if self._edges and rng.random() < 0.25:
            return self._cast(rng.choice(self._edges))
        if self._lo == self._hi:
            return self._cast(self._lo)
        span = self._hi - self._lo
        if math.isfinite(span) and span > 100.0 and rng.random() < 0.35:
            mag = 10.0 ** rng.uniform(-6.0, math.log10(max(1.0, abs(self._lo), abs(self._hi))))
            sign = -1.0 if rng.getrandbits(1) else 1.0
            v = sign * mag
            if self._lo <= v <= self._hi:
                return self._cast(v)
        return self._cast(rng.uniform(self._lo, self._hi))

    def shrink(self, value: float) -> Iterator[float]:
        if math.isnan(value) or math.isinf(value):
            if self._lo <= 0.0 <= self._hi:
                yield 0.0
            elif math.isfinite(self._lo):
                yield self._cast(self._lo)
            return
        target = (
            0.0
            if self._lo <= 0.0 <= self._hi
            else (self._lo if abs(self._lo) <= abs(self._hi) else self._hi)
        )
        if value == target and math.copysign(1.0, value) == math.copysign(1.0, target):
            return
        cands = [target]
        rounded = round(value)
        if self._lo <= rounded <= self._hi and rounded != value:
            cands.append(float(rounded))
        mid = target + (value - target) * 0.5
        if self._lo <= mid <= self._hi and mid != value:
            cands.append(self._cast(mid))
        seen: list[float] = [value]
        for c in cands:
            if not any(s == c and math.copysign(1.0, s) == math.copysign(1.0, c) for s in seen):
                seen.append(c)
                yield c


class _SampledFromStrategy(Strategy[T]):
    def __init__(self, elements: Sequence[T]) -> None:
        if not elements:
            raise ValueError("sampled_from requires a non-empty sequence")
        self._elems = tuple(elements)

    def draw(self, rng: random.Random) -> T:
        return rng.choice(self._elems)

    def shrink(self, value: T) -> Iterator[T]:
        try:
            idx = self._elems.index(value)
        except ValueError:
            return
        for i in range(idx):
            yield self._elems[i]


class _OneOfStrategy(Strategy[Any]):
    def __init__(self, strategies: Sequence[Strategy[Any]]) -> None:
        if not strategies:
            raise ValueError("one_of requires at least one strategy")
        self._strategies = tuple(strategies)

    def draw(self, rng: random.Random) -> Any:
        return rng.choice(self._strategies).draw(rng)


class _ListStrategy(Strategy[list[T]]):
    def __init__(
        self,
        element: Strategy[T],
        *,
        min_size: int = 0,
        max_size: int = 10,
        unique: bool = False,
    ) -> None:
        if min_size < 0 or max_size < min_size:
            raise ValueError(f"Invalid list size bounds: {min_size}..{max_size}")
        self._elem = element
        self._min = int(min_size)
        self._max = int(max_size)
        self._unique = bool(unique)

    def draw(self, rng: random.Random) -> list[T]:
        size = rng.randint(self._min, self._max)
        out: list[T] = []
        seen: list[T] = []
        attempts = 0
        max_attempts = size * 20 + 60
        while len(out) < size and attempts < max_attempts:
            attempts += 1
            val = self._elem.draw(rng)
            if self._unique:
                if val in seen:
                    continue
                seen.append(val)
            out.append(val)
        if len(out) < self._min:
            raise _AssumptionFailed("could not draw enough unique elements")
        return out

    def shrink(self, value: list[T]) -> Iterator[list[T]]:
        n = len(value)
        if n > self._min:
            if self._min == 0:
                yield []
            half = max(self._min, n // 2)
            if half < n:
                yield value[:half]
                yield value[n - half :]
            for i in range(n):
                cand = value[:i] + value[i + 1 :]
                if len(cand) >= self._min:
                    yield cand
        for i, item in enumerate(value):
            for shrunk_item in self._elem.shrink(item):
                if self._unique and shrunk_item in (value[:i] + value[i + 1 :]):
                    continue
                cand = list(value)
                cand[i] = shrunk_item
                yield cand


class _TupleStrategy(Strategy[tuple[Any, ...]]):
    def __init__(self, strategies: Sequence[Strategy[Any]]) -> None:
        self._strategies = tuple(strategies)

    def draw(self, rng: random.Random) -> tuple[Any, ...]:
        return tuple(s.draw(rng) for s in self._strategies)

    def shrink(self, value: tuple[Any, ...]) -> Iterator[tuple[Any, ...]]:
        for i, (s, v) in enumerate(zip(self._strategies, value)):
            for sv in s.shrink(v):
                lst = list(value)
                lst[i] = sv
                yield tuple(lst)


class _DictStrategy(Strategy[dict[str, Any]]):
    def __init__(self, mapping: Mapping[str, Strategy[Any]]) -> None:
        self._mapping = dict(mapping)

    def draw(self, rng: random.Random) -> dict[str, Any]:
        return {k: s.draw(rng) for k, s in self._mapping.items()}

    def shrink(self, value: dict[str, Any]) -> Iterator[dict[str, Any]]:
        for k, s in self._mapping.items():
            for sv in s.shrink(value[k]):
                cand = dict(value)
                cand[k] = sv
                yield cand


class _TextStrategy(Strategy[str]):
    def __init__(
        self,
        *,
        min_size: int = 0,
        max_size: int = 16,
        alphabet: str = "abcdefghijklmnopqrstuvwxyz0123456789_-",
    ) -> None:
        if not alphabet:
            raise ValueError("alphabet must be non-empty")
        self._min = int(min_size)
        self._max = int(max_size)
        self._alphabet = alphabet

    def draw(self, rng: random.Random) -> str:
        n = rng.randint(self._min, self._max)
        return "".join(rng.choice(self._alphabet) for _ in range(n))

    def shrink(self, value: str) -> Iterator[str]:
        if len(value) > self._min:
            if self._min == 0 and value:
                yield ""
            half = max(self._min, len(value) // 2)
            if half < len(value):
                yield value[:half]
            yield value[:-1]


class _NdarrayStrategy(Strategy[np.ndarray]):
    def __init__(
        self,
        dtype: Any,
        shape: tuple[int, ...] | Strategy[tuple[int, ...]],
        *,
        elements: Strategy[Any] | None = None,
        allow_views: bool = False,
        allow_readonly: bool = False,
        min_value: float | None = None,
        max_value: float | None = None,
        allow_nan: bool = False,
        allow_infinity: bool = False,
        special: Sequence[Any] = (),
    ) -> None:
        self._dtype = np.dtype(dtype)
        self._shape = shape
        self._elements = elements
        self._allow_views = bool(allow_views)
        self._allow_readonly = bool(allow_readonly)
        self._min_val = min_value
        self._max_val = max_value
        self._allow_nan = bool(allow_nan)
        self._allow_inf = bool(allow_infinity)
        self._special = tuple(special)

    def _draw_shape(self, rng: random.Random) -> tuple[int, ...]:
        if isinstance(self._shape, Strategy):
            return tuple(int(d) for d in self._shape.draw(rng))
        return tuple(int(d) for d in self._shape)

    def _maybe_make_view(self, arr: np.ndarray, rng: random.Random) -> np.ndarray:
        if self._allow_views and arr.ndim > 0 and arr.size > 0:
            mode = rng.randrange(4)
            if mode == 1:
                pad_shape = tuple(d * 2 for d in arr.shape)
                big = np.empty(pad_shape, dtype=arr.dtype)
                sl = tuple(slice(0, d * 2, 2) for d in arr.shape)
                big[sl] = arr
                arr = big[sl]
            elif mode == 2 and arr.ndim >= 2:
                perm = list(range(arr.ndim))
                perm[-1], perm[-2] = perm[-2], perm[-1]
                trans_shape = tuple(arr.shape[p] for p in perm)
                backing = np.empty(trans_shape, dtype=arr.dtype)
                view = np.transpose(backing, perm)
                view[...] = arr
                arr = view
            elif mode == 3:
                rev_backing = np.array(arr[::-1], copy=True)
                arr = rev_backing[::-1]
        if self._allow_readonly and rng.random() < 0.25:
            arr = arr.view()
            arr.setflags(write=False)
        return arr

    def draw(self, rng: random.Random) -> np.ndarray:
        shape = self._draw_shape(rng)
        size = math.prod(shape) if shape else 1
        if size == 0:
            return np.empty(shape, dtype=self._dtype)
        if self._elements is not None:
            vals = [self._elements.draw(rng) for _ in range(size)]
            arr = np.asarray(vals, dtype=self._dtype).reshape(shape)
            return self._maybe_make_view(arr, rng)

        np_rng = np.random.default_rng(rng.getrandbits(64))
        if self._dtype == np.bool_:
            arr = np_rng.integers(0, 2, size=shape, dtype=np.uint8).astype(np.bool_)
        elif np.issubdtype(self._dtype, np.integer):
            info = np.iinfo(self._dtype)
            lo = int(info.min if self._min_val is None else max(info.min, self._min_val))
            hi = int(info.max if self._max_val is None else min(info.max, self._max_val))
            arr = np_rng.integers(lo, hi, size=shape, endpoint=True, dtype=self._dtype)
            if self._special and size > 0:
                flat = arr.ravel()
                k = min(size, max(1, rng.randint(1, min(len(self._special), size))))
                for idx in rng.sample(range(size), k):
                    flat[idx] = self._dtype.type(rng.choice(self._special))
        else:
            lo_f = float(-100.0 if self._min_val is None else self._min_val)
            hi_f = float(100.0 if self._max_val is None else self._max_val)
            arr = np_rng.uniform(lo_f, hi_f, size=shape).astype(self._dtype)
            edge_vals: list[float] = list(self._special)
            if self._allow_nan:
                w = 32 if self._dtype == np.float32 else 64
                edge_vals.extend((_make_pos_nan(w), _make_neg_nan(w)))
            if self._allow_inf:
                edge_vals.extend((float("inf"), float("-inf")))
            if edge_vals and size > 0 and rng.random() < 0.7:
                flat = arr.ravel()
                k = min(size, rng.randint(1, min(6, size)))
                for idx in rng.sample(range(size), k):
                    flat[idx] = self._dtype.type(rng.choice(edge_vals))
        return self._maybe_make_view(arr, rng)

    def shrink(self, value: np.ndarray) -> Iterator[np.ndarray]:
        if value.size == 0:
            return
        if np.any(value != 0):
            yield np.zeros(value.shape, dtype=value.dtype)
        if np.issubdtype(value.dtype, np.floating) and np.all(np.isfinite(value)):
            yield (value * 0.5).astype(value.dtype)


class _CompositeRecord:
    """Tracks choices inside a @composite draw for replay-based shrinking."""

    def __init__(
        self,
        fn: Callable[..., Any],
        seed: int,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        self.fn = fn
        self.seed = seed
        self.args = args
        self.kwargs = kwargs
        self.choices: list[tuple[Strategy[Any], Any]] = []


class _CompositeStrategy(Strategy[T]):
    def __init__(
        self,
        fn: Callable[..., T],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        self._fn = fn
        self._args = args
        self._kwargs = kwargs
        self._last_record: _CompositeRecord | None = None

    def draw(self, rng: random.Random) -> T:
        sub_seed = rng.getrandbits(64)
        sub_rng = random.Random(sub_seed)
        rec = _CompositeRecord(self._fn, sub_seed, self._args, self._kwargs)

        def _draw(strat: Strategy[U]) -> U:
            val = strat.draw(sub_rng)
            rec.choices.append((strat, val))
            return val

        res = self._fn(_draw, *self._args, **self._kwargs)
        self._last_record = rec
        return res

    def shrink(self, value: T) -> Iterator[T]:
        del value
        rec = self._last_record
        if rec is None or not rec.choices:
            return
        for idx, (strat, orig_val) in enumerate(rec.choices):
            for shrunk_choice in strat.shrink(orig_val):
                replay_rng = random.Random(rec.seed)
                step = 0

                def _replay_draw(
                    s: Strategy[U],
                    _idx: int = idx,
                    _sc: Any = shrunk_choice,
                    _rng: random.Random = replay_rng,
                ) -> U:
                    nonlocal step
                    cur = step
                    step += 1
                    if cur < _idx:
                        return rec.choices[cur][1]
                    if cur == _idx:
                        return _sc
                    return s.draw(_rng)

                try:
                    yield self._fn(_replay_draw, *self._args, **self._kwargs)
                except Exception:
                    continue


def integers(
    min_value: int = -100,
    max_value: int = 100,
    *,
    special: Sequence[int] = (),
) -> Strategy[int]:
    return _IntStrategy(min_value, max_value, special=special)


def floats(
    min_value: float = -1e4,
    max_value: float = 1e4,
    *,
    allow_nan: bool = False,
    allow_infinity: bool = False,
    allow_subnormal: bool = True,
    allow_neg_zero: bool = True,
    special: Sequence[float] = (),
    width: int = 64,
) -> Strategy[float]:
    return _FloatStrategy(
        min_value=min_value,
        max_value=max_value,
        allow_nan=allow_nan,
        allow_infinity=allow_infinity,
        allow_subnormal=allow_subnormal,
        allow_neg_zero=allow_neg_zero,
        special=special,
        width=width,
    )


def booleans() -> Strategy[bool]:
    return _BoolStrategy()


def sampled_from(elements: Sequence[T]) -> Strategy[T]:
    return _SampledFromStrategy(elements)


def just(value: T) -> Strategy[T]:
    return _JustStrategy(value)


def one_of(*strategies: Strategy[Any]) -> Strategy[Any]:
    return _OneOfStrategy(strategies)


def lists(
    element: Strategy[T],
    *,
    min_size: int = 0,
    max_size: int = 10,
    unique: bool = False,
) -> Strategy[list[T]]:
    return _ListStrategy(element, min_size=min_size, max_size=max_size, unique=unique)


def tuples(*strategies: Strategy[Any]) -> Strategy[tuple[Any, ...]]:
    return _TupleStrategy(strategies)


def fixed_dictionaries(mapping: Mapping[str, Strategy[Any]]) -> Strategy[dict[str, Any]]:
    return _DictStrategy(mapping)


def text(
    *,
    min_size: int = 0,
    max_size: int = 16,
    alphabet: str = "abcdefghijklmnopqrstuvwxyz0123456789_-",
) -> Strategy[str]:
    return _TextStrategy(min_size=min_size, max_size=max_size, alphabet=alphabet)


def ndarrays(
    dtype: Any,
    shape: tuple[int, ...] | Strategy[tuple[int, ...]],
    *,
    elements: Strategy[Any] | None = None,
    allow_views: bool = False,
    allow_readonly: bool = False,
    min_value: float | None = None,
    max_value: float | None = None,
    allow_nan: bool = False,
    allow_infinity: bool = False,
    special: Sequence[Any] = (),
) -> Strategy[np.ndarray]:
    return _NdarrayStrategy(
        dtype=dtype,
        shape=shape,
        elements=elements,
        allow_views=allow_views,
        allow_readonly=allow_readonly,
        min_value=min_value,
        max_value=max_value,
        allow_nan=allow_nan,
        allow_infinity=allow_infinity,
        special=special,
    )


def composite(fn: Callable[..., T]) -> Callable[..., Strategy[T]]:
    """Decorator turning ``fn(draw, *args, **kwargs)`` into a composable Strategy."""

    @functools.wraps(fn)
    def _builder(*args: Any, **kwargs: Any) -> Strategy[T]:
        return _CompositeStrategy(fn, args, kwargs)

    return _builder


def _fmt_value(v: Any, max_len: int = 160) -> str:
    if isinstance(v, np.ndarray):
        s = (
            f"ndarray(shape={v.shape}, dtype={v.dtype}, "
            f"contig={v.flags.c_contiguous}, data={v.ravel()[:8].tolist()})"
        )
        return s if len(s) <= max_len else s[: max_len - 3] + "..."
    s = repr(v)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def _fmt_inputs(inputs: Mapping[str, Any]) -> str:
    return "{" + ", ".join(f"{k}={_fmt_value(v)}" for k, v in inputs.items()) + "}"


def forall(
    *,
    trials: int = 30,
    seed: int | Strategy[Any] = _DEFAULT_SEED,
    max_shrinks: int = 60,
    **strategies: Strategy[Any],
) -> Callable[[Callable[..., Any]], Callable[..., None]]:
    """Run a property test over randomized trials with automatic shrinking.

    Preserves non-strategy parameters (e.g., pytest fixtures like ``tmp_path`` or
    ``monkeypatch``) on the wrapped function's signature so pytest injects them.
    Honors ``PROP_TRIALS`` and ``PROP_SEED`` environment variables.
    """
    if isinstance(seed, Strategy):
        strategies = {"seed": seed, **strategies}
        rng_seed = _DEFAULT_SEED
    else:
        rng_seed = int(seed)
    if not strategies:
        raise ValueError("@forall requires at least one keyword strategy.")

    def _decorator(fn: Callable[..., Any]) -> Callable[..., None]:
        sig = inspect.signature(fn)
        missing = [k for k in strategies if k not in sig.parameters]
        if missing:
            raise TypeError(f"{fn.__name__} missing strategy parameter(s): {missing}")
        kept_params = [p for name, p in sig.parameters.items() if name not in strategies]

        @functools.wraps(fn)
        def _wrapped(*fixture_args: Any, **fixture_kwargs: Any) -> None:
            n_trials = _effective_trials(trials)
            env_seed = os.environ.get("PROP_SEED", "").strip()
            if env_seed:
                test_seed = int(env_seed)
            else:
                salt = sum(ord(c) * (i + 1) for i, c in enumerate(fn.__qualname__)) * 2654435761
                test_seed = (rng_seed ^ salt) & 0xFFFFFFFF
            rng = random.Random(test_seed)

            def _run_case(case: dict[str, Any]) -> BaseException | None:
                try:
                    fn(*fixture_args, **fixture_kwargs, **case)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except _AssumptionFailed:
                    raise
                except BaseException as exc:
                    if type(exc).__name__ in ("Skipped", "XFailed"):
                        raise
                    return exc
                return None

            completed = 0
            skipped = 0
            max_skips = max(n_trials * 20, 100)

            while completed < n_trials:
                try:
                    case = {k: strat.draw(rng) for k, strat in strategies.items()}
                except _AssumptionFailed:
                    skipped += 1
                    if skipped > max_skips:
                        raise AssertionError(
                            f"{fn.__qualname__}: too many unsatisfied assumptions ({skipped})"
                        ) from None
                    continue

                try:
                    exc = _run_case(case)
                except _AssumptionFailed:
                    skipped += 1
                    if skipped > max_skips:
                        raise AssertionError(
                            f"{fn.__qualname__}: too many unsatisfied assumptions ({skipped})"
                        ) from None
                    continue

                if exc is None:
                    completed += 1
                    continue

                best_case = case
                best_exc = exc
                shrinks_done = 0
                attempts = 0
                improved = True
                while improved and attempts < max_shrinks:
                    improved = False
                    for key, strat in strategies.items():
                        for shrunk_val in strat.shrink(best_case[key]):
                            if attempts >= max_shrinks:
                                break
                            attempts += 1
                            cand = dict(best_case)
                            cand[key] = shrunk_val
                            try:
                                cand_exc = _run_case(cand)
                            except _AssumptionFailed:
                                continue
                            if cand_exc is not None:
                                best_case = cand
                                best_exc = cand_exc
                                shrinks_done += 1
                                improved = True
                                break
                        if improved or attempts >= max_shrinks:
                            break

                msg = (
                    f"Property {fn.__qualname__} failed on trial {completed + 1}/{n_trials} "
                    f"(seed={test_seed}, shrinks={shrinks_done})\n"
                    f"Minimal failing input: {_fmt_inputs(best_case)}\n"
                    f"Failure ({type(best_exc).__name__}): {best_exc}"
                )
                raise AssertionError(msg) from best_exc

        _wrapped.__signature__ = sig.replace(parameters=kept_params)  # type: ignore[attr-defined]
        return _wrapped

    return _decorator
