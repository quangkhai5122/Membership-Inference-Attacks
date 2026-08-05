from __future__ import annotations

from pathlib import Path

import numpy as np

from source.route1_csbm.real_data import load_real_graph


def test_cora_binary_top2_loader(tmp_path: Path) -> None:
    (tmp_path / "cora.content").write_text(
        "1\t1\t0\tA\n2\t0\t1\tA\n3\t1\t1\tB\n4\t0\t1\tB\n5\t1\t0\tC\n",
        encoding="utf-8",
    )
    (tmp_path / "cora.cites").write_text("1\t2\n2\t3\n3\t4\n4\t5\n", encoding="utf-8")
    graph = load_real_graph("cora", tmp_path, label_mode="binary_top2")
    assert graph.num_nodes == 4
    assert set(np.unique(graph.y)) == {-1, 1}
    assert graph.adjacency.shape == (4, 4)
    assert np.all(graph.adjacency.diagonal() == 0)

