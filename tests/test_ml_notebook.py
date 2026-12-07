"""The ML Notebook page must show every saved notebook cell exactly once, execute nothing and run without errors."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _cells(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))["cells"]


def test_every_notebook_cell_appears_exactly_once():
    from showcase.ml_notebook import iter_cells
    from showcase.notebook_view import NOTEBOOKS, split_source
    seen = {}
    for key, index, part in iter_cells():
        seen.setdefault((key, index), []).append(part)
    for key, meta in NOTEBOOKS.items():
        cells = _cells(meta["path"])
        expected = {(key, i) for i in range(len(cells))}
        present = {k for k in seen if k[0] == key}
        assert present == expected, f"{meta['label']}: missing {sorted(expected - present)}, extra {sorted(present - expected)}"
        for (k, i), parts in seen.items():
            if k != key:
                continue
            if parts == [None]:
                continue
            # a split cell must be shown as exactly its two halves, at the same marker, covering the whole text
            assert sorted(p[0] for p in parts) == ["before", "from"] and len({p[1] for p in parts}) == 1, (k, i, parts)
            text = "".join(cells[i]["source"])
            before, after = split_source(text, parts[0][1])
            assert before + after == text and before.strip() and after.strip()


def test_saved_outputs_are_kept_complete():
    """The renderer keeps every saved figure and table of the notebooks (nothing dropped or replaced)."""
    from showcase.notebook_view import NOTEBOOKS, load_notebook
    for key, meta in NOTEBOOKS.items():
        raw = _cells(meta["path"])
        parsed = load_notebook.__wrapped__(key) if hasattr(load_notebook, "__wrapped__") else load_notebook(key)
        images = sum(1 for c in raw for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
        tables = sum(1 for c in raw for o in c.get("outputs", [])
                     if "text/html" in o.get("data", {}) and "image/png" not in o.get("data", {}))
        got = [o["kind"] for c in parsed["cells"] for o in c["outputs"]]
        assert got.count("image") == images and got.count("html") == tables
        for c_raw, c in zip(raw, parsed["cells"]):
            assert c["source"] == "".join(c_raw["source"]) and c["count"] == c_raw.get("execution_count")


@pytest.mark.parametrize("raw, forbidden", [
    ('<table><tr><td onclick="alert(1)">1</td></tr></table>', "onclick"),
    ("<div><script>alert(1)</script>x</div>", "script"),
    ('<style>body{display:none}</style><table class="dataframe"><td>2</td></table>', "display:none"),
    ('<a href="javascript:alert(1)">x</a><img src=x onerror=alert(1)>', "javascript"),
    ('<td style="background:url(javascript:x)">3</td>', "style"),
    ("<iframe src='https://example.com'></iframe>ok", "iframe"),
])
def test_html_sanitizer_removes_active_content(raw, forbidden):
    from showcase.notebook_view import sanitize_html
    clean = sanitize_html(raw)
    assert forbidden not in clean.lower() and "<img" not in clean and "<a" not in clean


def test_sanitizer_keeps_dataframe_tables():
    from showcase.notebook_view import sanitize_html
    clean = sanitize_html('<table border="1" class="dataframe"><thead><tr><th>a &amp; b</th></tr></thead>'
                          '<tbody><tr><td colspan="2">1.0</td></tr></tbody></table>')
    assert clean == ('<table class="dataframe"><thead><tr><th>a &amp; b</th></tr></thead>'
                     '<tbody><tr><td colspan="2">1.0</td></tr></tbody></table>')


def test_ml_notebook_page_runs_and_shows_verified_result():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=300).run()
    app.switch_page("showcase/p_notebook.py").run()
    assert not app.exception, [e.value for e in app.exception]
    headers = [h.value for h in app.header]
    assert len([h for h in headers if h[:2].isdigit()]) == 19
    assert any("620/620 correct" in s.value for s in app.success)
    assert not app.error, [e.value for e in app.error]
    assert any("live prediction equals the saved notebook prediction" in s.value for s in app.success)


def _plain_outputs(path, index):
    cell = _cells(path)[index]
    return ["".join(o["data"]["text/plain"]) for o in cell["outputs"] if "text/plain" in o.get("data", {})]


def _streams(path, index):
    return "".join("".join(o["text"]) for o in _cells(path)[index]["outputs"] if o["output_type"] == "stream")


def test_displayed_notebook_outputs_match_the_saved_artifacts():
    """Numbers shown by the page twice (saved notebook output and saved result file) must agree."""
    import ast
    import re
    import pandas as pd
    main, apx = "notebooks/TRACK_DNA.ipynb", "notebooks/TRACK_DNA_Academic_Appendix.ipynb"
    metrics = json.loads((ROOT / "results" / "final_metrics.json").read_text())["test_metrics"]
    # Main In[45] (cell 83): the 2025 test metrics
    shown = dict(re.findall(r"^(\w+)\s+([\d.]+)$", _plain_outputs(main, 83)[0], re.M))
    for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_ovr_macro"):
        assert round(float(shown[key]), 4) == round(metrics[key], 4)
    assert float(shown["test_laps"]) == metrics["test_laps"] == 620 and float(shown["errors"]) == metrics["errors"]
    # ... and the classification report (support per class) vs results/classification_report.csv
    report = pd.read_csv(ROOT / "results" / "classification_report.csv", index_col=0)
    for circuit, support in report["support"].iloc[:6].items():
        assert re.search(rf"^{re.escape(circuit)}\s+1\.0\s+1\.0\s+1\.0\s+{support:.1f}$", _plain_outputs(main, 83)[1], re.M)
    # Main In[47] (cell 85): baselines vs results/baselines.csv
    baselines = pd.read_csv(ROOT / "results" / "baselines.csv")
    text = _plain_outputs(main, 85)[0]
    for row in baselines.itertuples():
        assert f"{row[2]:.4f}" in text and f"{row[3]:.4f}" in text
    # Main In[40] (cell 72): best parameters vs results/academic_review/grid_best.csv
    grid_best = pd.read_csv(ROOT / "results" / "academic_review" / "grid_best.csv")
    streams = _streams(main, 72)
    for row in grid_best.itertuples():
        params = ast.literal_eval(row[3])
        printed = re.search(rf"{row[1]}: \d+ candidates in \d+ s -> (\{{.*\}})", streams).group(1)
        assert ast.literal_eval(printed) == {k.replace("model__", ""): v for k, v in params.items()}
    # Appendix In[14] (cell 28): mean ± SD vs results/academic_review/appendix_default_summary.csv
    summary = pd.read_csv(ROOT / "results" / "academic_review" / "appendix_default_summary.csv")
    streams = _streams(apx, 28)
    for row in summary.itertuples():
        acc, f1 = row[2].replace("±", "+/-"), row[3].replace("±", "+/-")
        assert re.search(rf"{row[1]}\s+accuracy = {re.escape(acc)} \| macro F1 = {re.escape(f1)}", streams)
