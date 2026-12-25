from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class EditorSession:
    """Identity and generation state for the currently active AP document."""

    source_key: str | None = None
    generation: int = 0

    def activate_source(self, path: str | Path) -> int:
        """Make *path* active and invalidate work started for the previous source."""
        self.source_key = self._canonical_key(path)
        return self.advance_generation()

    def clear_source(self) -> int:
        """Clear the active source and invalidate all outstanding work."""
        self.source_key = None
        return self.advance_generation()

    def advance_generation(self) -> int:
        self.generation += 1
        return self.generation

    def accepts(self, generation: int, source_path: str | Path | None = None) -> bool:
        """Check whether an asynchronous result still belongs to this session."""
        if generation != self.generation:
            return False
        return source_path is None or self._canonical_key(source_path) == self.source_key

    @staticmethod
    def _canonical_key(path: str | Path) -> str:
        return str(Path(path).expanduser().resolve())
