"""Simple component registry for triggers/reasoners/perceivers."""
from __future__ import annotations

from typing import Any, Callable


class ComponentRegistry:
    def __init__(self) -> None:
        self._components: dict[str, dict[str, Any]] = {}

    def register(self, kind: str, name: str | None = None) -> Callable:
        def deco(obj: Any) -> Any:
            key = name or getattr(obj, "name", None) or getattr(obj, "__name__", None)
            if not key:
                raise ValueError("component needs a name")
            bucket = self._components.setdefault(kind, {})
            if key in bucket:
                raise ValueError(f"duplicate {kind} component: {key}")
            bucket[key] = obj
            return obj
        return deco

    def add(self, kind: str, name: str, obj: Any) -> None:
        bucket = self._components.setdefault(kind, {})
        if name in bucket:
            raise ValueError(f"duplicate {kind} component: {name}")
        bucket[name] = obj

    def get(self, kind: str, name: str) -> Any:
        try:
            return self._components[kind][name]
        except KeyError as exc:
            raise KeyError(f"unknown {kind} component: {name}") from exc

    def list(self, kind: str) -> list[str]:
        return sorted(self._components.get(kind, {}))

    def create(self, kind: str, name: str, *args: Any, **kwargs: Any) -> Any:
        obj = self.get(kind, name)
        return obj(*args, **kwargs) if isinstance(obj, type) else obj


REGISTRY = ComponentRegistry()
