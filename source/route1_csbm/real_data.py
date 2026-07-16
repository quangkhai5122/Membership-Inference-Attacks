from __future__ import annotations

from collections import Counter
from os import PathLike
from pathlib import Path
from typing import Hashable, Sequence

import numpy as np
from scipy import sparse

from .types import GraphData


_SUPPORTED_DATASETS = {"cora", "chameleon"}
_SUPPORTED_LABEL_MODES = {"multiclass", "binary_top2", "binary"}


def _find_dataset_files(root: Path, dataset: str) -> tuple[Path, Path]:
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root must be a directory: {root}")

    if dataset == "cora":
        names = ("cora.content", "cora.cites")
        relative_directories = (Path(), Path("cora"), Path("cora") / "cora", Path("raw"))
    else:
        names = ("out1_node_feature_label.txt", "out1_graph_edges.txt")
        relative_directories = (
            Path(),
            Path("chameleon"),
            Path("chameleon") / "raw",
            Path("raw"),
        )

    for relative_directory in relative_directories:
        directory = root / relative_directory
        paths = (directory / names[0], directory / names[1])
        if paths[0].is_file() and paths[1].is_file():
            return paths

    # Archives are often unpacked with one extra wrapper directory. Search as
    # a last resort, but reject ambiguous layouts rather than silently mixing
    # files from two copies of a dataset.
    first_candidates = sorted(root.rglob(names[0]))
    paired = [(path, path.parent / names[1]) for path in first_candidates if (path.parent / names[1]).is_file()]
    if len(paired) == 1:
        return paired[0]
    if len(paired) > 1:
        locations = ", ".join(str(first.parent) for first, _ in paired)
        raise ValueError(f"Multiple {dataset} datasets found below {root}: {locations}")
    raise FileNotFoundError(
        f"Could not find both {names[0]!r} and {names[1]!r} below {root}. "
        "This loader does not download data."
    )


def _nonempty_lines(path: Path) -> list[tuple[int, str]]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            return [(number, line.strip()) for number, line in enumerate(handle, start=1) if line.strip()]
    except UnicodeDecodeError as exc:
        raise ValueError(f"Dataset file is not valid UTF-8: {path}") from exc


def _parse_cora_nodes(path: Path) -> tuple[list[str], np.ndarray, list[str]]:
    lines = _nonempty_lines(path)
    if not lines:
        raise ValueError(f"Cora node file is empty: {path}")

    node_ids: list[str] = []
    labels: list[str] = []
    features: list[list[float]] = []
    expected_dimension: int | None = None
    seen: set[str] = set()
    for line_number, line in lines:
        fields = line.split()
        if len(fields) < 3:
            raise ValueError(
                f"Malformed Cora node row at {path}:{line_number}; expected id, features, and label"
            )
        node_id, feature_tokens, label = fields[0], fields[1:-1], fields[-1]
        if node_id in seen:
            raise ValueError(f"Duplicate Cora node id {node_id!r} at {path}:{line_number}")
        seen.add(node_id)
        if expected_dimension is None:
            expected_dimension = len(feature_tokens)
        elif len(feature_tokens) != expected_dimension:
            raise ValueError(
                f"Inconsistent Cora feature dimension at {path}:{line_number}: "
                f"expected {expected_dimension}, got {len(feature_tokens)}"
            )
        try:
            row = [float(value) for value in feature_tokens]
        except ValueError as exc:
            raise ValueError(f"Non-numeric Cora feature at {path}:{line_number}") from exc
        if not np.all(np.isfinite(row)):
            raise ValueError(f"Non-finite Cora feature at {path}:{line_number}")
        node_ids.append(node_id)
        features.append(row)
        labels.append(label)

    return node_ids, np.asarray(features, dtype=np.float64), labels


def _split_three_fields(line: str) -> list[str]:
    fields = [field.strip() for field in line.split("\t")]
    if len(fields) == 3:
        return fields
    return line.split(maxsplit=2)


def _parse_chameleon_nodes(path: Path) -> tuple[list[str], np.ndarray, list[int]]:
    lines = _nonempty_lines(path)
    if not lines:
        raise ValueError(f"Chameleon node file is empty: {path}")

    first_fields = _split_three_fields(lines[0][1])
    if first_fields and first_fields[0].strip().lower() in {"node_id", "node", "id"}:
        lines = lines[1:]
    if not lines:
        raise ValueError(f"Chameleon node file contains a header but no nodes: {path}")

    node_ids: list[str] = []
    labels: list[int] = []
    features: list[list[float]] = []
    expected_dimension: int | None = None
    seen: set[str] = set()
    for line_number, line in lines:
        fields = _split_three_fields(line)
        if len(fields) != 3:
            raise ValueError(
                f"Malformed Chameleon node row at {path}:{line_number}; "
                "expected node_id, comma-separated features, and label"
            )
        node_id, feature_field, label_field = fields
        if not node_id:
            raise ValueError(f"Empty Chameleon node id at {path}:{line_number}")
        if node_id in seen:
            raise ValueError(f"Duplicate Chameleon node id {node_id!r} at {path}:{line_number}")
        seen.add(node_id)
        feature_tokens = [value.strip() for value in feature_field.split(",")]
        if not feature_tokens or any(not value for value in feature_tokens):
            raise ValueError(f"Malformed Chameleon feature vector at {path}:{line_number}")
        if expected_dimension is None:
            expected_dimension = len(feature_tokens)
        elif len(feature_tokens) != expected_dimension:
            raise ValueError(
                f"Inconsistent Chameleon feature dimension at {path}:{line_number}: "
                f"expected {expected_dimension}, got {len(feature_tokens)}"
            )
        try:
            row = [float(value) for value in feature_tokens]
            label = int(label_field)
        except ValueError as exc:
            raise ValueError(f"Non-numeric Chameleon value at {path}:{line_number}") from exc
        if not np.all(np.isfinite(row)):
            raise ValueError(f"Non-finite Chameleon feature at {path}:{line_number}")
        node_ids.append(node_id)
        features.append(row)
        labels.append(label)

    return node_ids, np.asarray(features, dtype=np.float64), labels


def _parse_edges(path: Path, node_to_index: dict[str, int], *, has_header: bool) -> sparse.csr_matrix:
    lines = _nonempty_lines(path)
    if has_header and lines:
        header_fields = lines[0][1].split()
        if header_fields and header_fields[0].lower() in {"node_id", "node", "source", "src"}:
            lines = lines[1:]

    rows: list[int] = []
    columns: list[int] = []
    for line_number, line in lines:
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"Malformed edge row at {path}:{line_number}; expected exactly two node ids")
        source, target = fields
        missing = [node_id for node_id in (source, target) if node_id not in node_to_index]
        if missing:
            raise ValueError(
                f"Edge at {path}:{line_number} references unknown node id(s): {', '.join(missing)}"
            )
        source_index, target_index = node_to_index[source], node_to_index[target]
        if source_index == target_index:
            continue
        rows.extend((source_index, target_index))
        columns.extend((target_index, source_index))

    num_nodes = len(node_to_index)
    adjacency = sparse.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, columns)),
        shape=(num_nodes, num_nodes),
        dtype=np.float64,
    )
    adjacency.sum_duplicates()
    if adjacency.nnz:
        adjacency.data.fill(1.0)
    diagonal = adjacency.diagonal()
    if np.any(diagonal != 0.0):
        adjacency = (adjacency - sparse.diags(diagonal)).tocsr()
    adjacency.eliminate_zeros()
    adjacency.sort_indices()
    return adjacency


def _class_sort_key(value: Hashable) -> tuple[str, object]:
    if isinstance(value, (int, np.integer)):
        return ("0-number", int(value))
    if isinstance(value, (float, np.floating)):
        return ("0-number", float(value))
    return ("1-text", str(value))


def _resolve_requested_class(value: object, available: Sequence[Hashable]) -> Hashable:
    exact = [candidate for candidate in available if candidate == value]
    if len(exact) == 1:
        return exact[0]
    textual = [candidate for candidate in available if str(candidate) == str(value)]
    if len(textual) == 1:
        return textual[0]
    choices = ", ".join(repr(candidate) for candidate in available)
    raise ValueError(f"Requested class {value!r} is not uniquely present; available classes: {choices}")


def _json_class(value: Hashable) -> int | float | str:
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value)
    return str(value)


def _encode_labels(
    x: np.ndarray,
    raw_labels: Sequence[Hashable],
    adjacency: sparse.csr_matrix,
    label_mode: str,
    binary_classes: Sequence[object] | None,
) -> tuple[np.ndarray, np.ndarray, sparse.csr_matrix, list[Hashable], dict[str, object]]:
    counts = Counter(raw_labels)
    classes = sorted(counts, key=_class_sort_key)
    if not classes:
        raise ValueError("Dataset contains no classes")

    original_nodes = len(raw_labels)
    original_edges = int(sparse.triu(adjacency, k=1).nnz)
    if label_mode == "multiclass":
        if binary_classes is not None:
            raise ValueError("binary_classes may only be supplied with label_mode='binary_top2'")
        class_to_label = {class_value: index for index, class_value in enumerate(classes)}
        y = np.fromiter((class_to_label[value] for value in raw_labels), dtype=np.int64, count=original_nodes)
        selected_classes = classes
        retained_counts = counts
    else:
        if len(classes) < 2:
            raise ValueError("Binary mode requires at least two classes")
        if binary_classes is None:
            ranked = sorted(classes, key=lambda value: (-counts[value], _class_sort_key(value)))
            selected_classes = ranked[:2]
        else:
            if isinstance(binary_classes, (str, bytes)) or len(binary_classes) != 2:
                raise ValueError("binary_classes must contain exactly two distinct classes")
            selected_classes = [
                _resolve_requested_class(binary_classes[0], classes),
                _resolve_requested_class(binary_classes[1], classes),
            ]
            if selected_classes[0] == selected_classes[1]:
                raise ValueError("binary_classes must contain two distinct classes")

        # The order is deterministic for top-2 selection and explicitly
        # controlled by the caller otherwise: first -> -1, second -> +1.
        keep = np.fromiter(
            (value == selected_classes[0] or value == selected_classes[1] for value in raw_labels),
            dtype=bool,
            count=original_nodes,
        )
        selected_raw = [value for value, retain in zip(raw_labels, keep.tolist()) if retain]
        x = np.asarray(x[keep], dtype=np.float64)
        adjacency = adjacency[keep][:, keep].tocsr()
        adjacency.sort_indices()
        y = np.fromiter(
            (-1 if value == selected_classes[0] else 1 for value in selected_raw),
            dtype=np.int64,
            count=len(selected_raw),
        )
        retained_counts = Counter(selected_raw)

    retained_edges = int(sparse.triu(adjacency, k=1).nnz)
    serial_classes = [_json_class(value) for value in selected_classes]
    encoded_labels = list(range(len(selected_classes))) if label_mode == "multiclass" else [-1, 1]
    metadata: dict[str, object] = {
        "classes": serial_classes,
        "encoded_labels": encoded_labels,
        "class_encoding": {
            str(_json_class(value)): int(encoded)
            for value, encoded in zip(selected_classes, encoded_labels)
        },
        "class_counts_original": {
            str(_json_class(value)): int(counts[value]) for value in classes
        },
        "class_counts_retained": {
            str(_json_class(value)): int(retained_counts[value]) for value in selected_classes
        },
        "num_nodes_original": int(original_nodes),
        "num_nodes_retained": int(y.size),
        "num_nodes_removed": int(original_nodes - y.size),
        "num_edges_original": original_edges,
        "num_edges_retained": retained_edges,
        "num_edges_removed": int(original_edges - retained_edges),
    }
    return x, y, adjacency, selected_classes, metadata


def load_real_graph(
    name: str,
    root: str | PathLike[str],
    label_mode: str = "multiclass",
    binary_classes: Sequence[object] | None = None,
    normalize_features: bool = True,
) -> GraphData:
    """Load a local raw Cora or Geom-GCN Chameleon graph.

    Parameters
    ----------
    name:
        ``"cora"`` or ``"chameleon"`` (case-insensitive).
    root:
        A directory containing the two raw files, or a parent directory with
        one unambiguous dataset copy. No files are downloaded.
    label_mode:
        ``"multiclass"`` maps classes to ``0, ..., C - 1``. The
        ``"binary_top2"`` mode retains an induced subgraph of the two largest
        classes (ties are broken by class value) and maps them to ``-1, +1``.
        ``"binary"`` is accepted as an alias of ``"binary_top2"``.
    binary_classes:
        Optional ordered pair overriding top-2 selection. The first class is
        encoded as ``-1`` and the second as ``+1``.
    """

    dataset = str(name).strip().lower().replace("-", "_")
    if dataset == "chameleon_geom_gcn":
        dataset = "chameleon"
    if dataset not in _SUPPORTED_DATASETS:
        choices = ", ".join(sorted(_SUPPORTED_DATASETS))
        raise ValueError(f"Unsupported real graph {name!r}; expected one of: {choices}")

    mode = str(label_mode).strip().lower().replace("-", "_")
    if mode not in _SUPPORTED_LABEL_MODES:
        choices = ", ".join(sorted(_SUPPORTED_LABEL_MODES))
        raise ValueError(f"Unsupported label_mode {label_mode!r}; expected one of: {choices}")
    if mode == "binary":
        mode = "binary_top2"

    node_path, edge_path = _find_dataset_files(Path(root).expanduser(), dataset)
    if dataset == "cora":
        node_ids, x, raw_labels = _parse_cora_nodes(node_path)
        adjacency = _parse_edges(edge_path, {value: index for index, value in enumerate(node_ids)}, has_header=False)
    else:
        node_ids, x, raw_labels = _parse_chameleon_nodes(node_path)
        adjacency = _parse_edges(edge_path, {value: index for index, value in enumerate(node_ids)}, has_header=True)

    x, y, adjacency, selected_classes, label_metadata = _encode_labels(
        x=x,
        raw_labels=raw_labels,
        adjacency=adjacency,
        label_mode=mode,
        binary_classes=binary_classes,
    )
    if normalize_features:
        row_scale = np.sum(np.abs(x), axis=1, keepdims=True)
        row_scale[row_scale == 0.0] = 1.0
        x = x / row_scale
    graph_id_classes = "-".join(str(_json_class(value)) for value in selected_classes)
    graph_id = f"real-{dataset}-{mode}-{graph_id_classes}"
    metadata: dict[str, object] = {
        "generator": "local_raw_dataset",
        "dataset": dataset,
        "label_mode": mode,
        "node_file": str(node_path.resolve()),
        "edge_file": str(edge_path.resolve()),
        "feature_normalization": "row_l1" if normalize_features else "none",
        **label_metadata,
    }
    return GraphData(
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.int64),
        adjacency=adjacency.astype(np.float64, copy=False).tocsr(),
        graph_id=graph_id,
        metadata=metadata,
    )


__all__ = ["load_real_graph"]
