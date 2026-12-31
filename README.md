# Ten Drives

Opponent-adjusted ratings for every FBS football team, updated weekly.

| Path | What it is |
|---|---|
| `site/` | The whole website. Any static host can serve this folder. |
| `site/data/` | The numbers, one file per season. `build.py` writes these. |
| `build.py` | Downloads the latest games and recalculates everything. |
| `.github/workflows/update.yml` | Runs `build.py` every Sunday from August to January and republishes the site. |

## How it goes online

GitHub Pages serves the `site/` folder at https://zag-14.github.io/Ten-Drives/.

One-time setup: in **Settings > Pages**, set **Source** to **GitHub Actions**. Then go to
**Actions > Update ratings and publish site** and press **Run workflow**.

After that, the workflow runs by itself every Sunday from August to January, and again whenever
`main` changes. GitHub pauses scheduled workflows after 60 days without repository activity, so
press **Run workflow** once each August.

## Run it on your computer

```
pip install -r requirements.txt
python build.py
python -m http.server -d site
```

Then open http://localhost:8000. Use `python build.py --all` to rebuild every season, which you
need after changing a model setting.

## Change things

- **Name:** search for "Ten Drives" in `site/index.html`.
- **Colors:** the `:root` line near the top of `site/index.html`.
- **Model:** the settings block near the top of `build.py`.

## Data and credit

Game data comes from [SportsDataverse](https://www.sportsdataverse.org/) under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), so keep the credit in the site footer.
No API key is needed.
