# TRACK DNA — Deployment guide

The app is a **Streamlit** app (`app.py`). It needs a host that keeps a Python server running with a WebSocket connection.

**Vercel cannot run it.** Vercel serves static sites and short serverless functions, so Streamlit would not work there.

**Checked on 2026-12-06:** a fresh clone of the repository passes all 53 tests, including every app page. Everything the app needs is in the repo:
- the model;
- `results/`;
- `data/processed` and `data/samples`;
- `assets/`;
- `.streamlit/config.toml`.

## Option A — Streamlit Community Cloud (recommended, free)

1. Open **https://share.streamlit.io** and click **Continue with GitHub**. Sign in as `kenzyyy132`, the owner of the repo. When asked, allow access to **private** repositories.
2. Click **Create app** → **Deploy a public app from GitHub** (the label says "public", but apps from a private repo stay private; see step 5). Fill in:

   | Field | Value |
   |---|---|
   | Repository | `kenzyyy132/trackdna` |
   | Branch | `main` |
   | Main file path | `app.py` |
   | App URL | e.g. `trackdna` → `https://trackdna.streamlit.app` (pick any free name) |

3. Open **Advanced settings** → **Python version** → choose **3.13**, because the pinned package versions need it. No secrets are needed.
4. Click **Deploy**.
   - The first build installs `requirements.txt` and takes a few minutes.
   - After that, every `git push` to `main` redeploys the app automatically.
5. **Who can see it.** An app deployed from a private repository is private.
   - Open the app's **Share** button and invite viewers by e-mail: the teammate, the instructor and the TA.
   - Making it fully public is a team decision. The app shows real F1-derived sample laps (F1 data © Formula One World Championship Ltd; non-commercial academic use), so invite-only is the safer choice.

**If the build fails:**
- Open **Manage app → Logs**.
- The usual cause is the Python version: set it to 3.13 in **Settings → General** and reboot the app.

## Option B — Hugging Face Spaces (free alternative)

1. Create a Space with the **Streamlit** SDK, set to **Private**.
2. Push this repository to the Space's git remote.

The Space needs the same `requirements.txt`. Hugging Face uses its own Python version; set it in the Space README header if needed.

## Vercel

Use Vercel only for an optional static landing page that links to the Streamlit app. The machine-learning app itself must run on Option A or B.

## Run locally (always works)

```powershell
.venv\Scripts\python.exe -m streamlit run app.py     # http://localhost:8501
```
