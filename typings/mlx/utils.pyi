"""Repository-used mlx.utils tree APIs."""

from collections.abc import Mapping, Sequence

type Tree[T] = T | Sequence[Tree[T]] | Mapping[str, Tree[T]]

def tree_flatten[T](
    tree: Tree[T], prefix: str = "", destination: list[tuple[str, T]] | None = None
) -> list[tuple[str, T]]: ...
