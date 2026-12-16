# notebooks

`eval_colab.ipynb` runs the Phase 1 harness on a Colab CPU runtime: same code, no Postgres.

## Local: make the data file

```bash
uv run python -m scripts.export_events --out data/events_Video_Games.npz
```

~47 MB for 4.6M events (24 s). Upload it to Google Drive, e.g. `MyDrive/shopsense/`.

## Colab

### Option A — open the notebook from GitHub (needs the repo pushed)

1. Push once (there is no remote yet):
   `git remote add origin https://github.com/<you>/shopsense.git && git push -u origin master`
2. Open https://colab.research.google.com -> tab **GitHub** -> paste the repo URL -> pick
   `notebooks/eval_colab.ipynb`.
3. Set `REPO` in the first code cell to that URL, then **Runtime -> Run all**.

Direct link once pushed:

```
https://colab.research.google.com/github/<you>/shopsense/blob/master/notebooks/eval_colab.ipynb
```

### Option B — clone by hand, notebook already open

```python
!git clone https://github.com/<you>/shopsense.git /content/ShopSense
%cd /content/ShopSense
```

### Option C — repo not on GitHub

Upload `notebooks/eval_colab.ipynb` to Colab (File -> Upload notebook) and copy `app/` + `scripts/`
into `/content/ShopSense` yourself. Option A is less work.

## No `pip install` needed

`scripts/eval.py --events-npz` imports the DB layer lazily, so that path needs only numpy + scipy.
Keep it that way: `tests/test_scripts.py::test_run_eval_from_npz_matches_run_eval_from_db` guards it.

Runtime: CPU is enough (no GPU). ~30 min, mostly scoring; it prints one line per split.
