# Connecting your Kaggle account

Do these steps yourself. Your key is a password: never paste it into chat, code, notebooks or git.

## 1. Install the Kaggle CLI

```powershell
pip install --upgrade kaggle kagglehub
```

## 2. Create a token

1. Sign in at https://www.kaggle.com → profile picture → **Settings**.
2. In the **API** section, create a new token.

Kaggle currently offers two kinds of credentials. Either works with a recent `kaggle` CLI:

### Option A — API token (newer)

Kaggle shows a token starting with `KGAT_`. Save it as a file:

- Windows: `C:\Users\<you>\.kaggle\access_token` (file content = the token only)

or set an environment variable for your user (PowerShell, then reopen the terminal):

```powershell
setx KAGGLE_API_TOKEN "paste-your-token-here"
```

### Option B — legacy `kaggle.json`

If Kaggle gives you a `kaggle.json` file (`{"username": "...", "key": "..."}`), move it to:

- Windows: `C:\Users\<you>\.kaggle\kaggle.json`

## 3. Check it works

```powershell
kaggle competitions list
python scripts/check_kaggle.py
```

A `401 Unauthorized` error means the token is wrong, expired or in the wrong place.

## 4. Get access to FIW

On kaggle.com, open the competition **Recognizing Faces in the Wild**, click **Join / Late submission**
and accept the rules. Downloads fail with `403` until you do.

## Keep it safe

- The token lives in your home folder, **not** in this project.
- `.gitignore` already excludes `kaggle.json`, `access_token` and `.env`.
- If a token ever leaks, delete it on kaggle.com and create a new one.

## Using Kaggle GPUs from Claude Code

- Notebooks in `notebooks/` can be pushed with `kaggle kernels push` (each needs a `kernel-metadata.json`
  with `"enable_gpu": true`) and results pulled back with `kaggle kernels output`.
- Data stays on Kaggle; only small result files come back to `results/`.
