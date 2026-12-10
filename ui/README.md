# Operator dashboard

Streamlit dashboard over real pipeline output. See [docs/ui/README.md](../docs/ui/README.md)
for the full guide.

From the repository root:

```sh
python -m celltwin.pipeline.run --demo --data-root artifacts/runs/platform-demo --config docs/platform/demo.json
streamlit run ui/app.py
python -m unittest discover -s tests -p test_ui.py -v
```

`app.py` inserts the repository root on `sys.path` at startup, so the bare
`streamlit` console script resolves the `ui`, `celltwin` and `simulation`
packages; `python -m streamlit run ui/app.py` works as well.

Layout: [app.py](app.py) (Streamlit UI), [data.py](data.py) (read-only SQLite/NPZ
access, no Streamlit dependency), [figures.py](figures.py) (Plotly builders with
explicit empty states, no Streamlit dependency).
