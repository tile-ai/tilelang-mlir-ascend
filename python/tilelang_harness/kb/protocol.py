"""Public interface for knowledge providers."""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class KnowledgeBackend(Protocol):
    name: str

    def search(self, query: str = "", *, target: str | None = None, limit: int = 20) -> list[dict[str, Any]]: ...
    def read(self, card_id: str, *, target: str | None = None) -> str: ...
    def distill(self, entry: dict[str, Any], *, target: str | None = None) -> dict[str, Any]: ...
