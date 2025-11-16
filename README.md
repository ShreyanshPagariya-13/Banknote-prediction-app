## Banknote Authentication — ML Models and Streamlit App

This project trains Random Forest and XGBoost models on the Banknote Authentication dataset and deploys the best model with Streamlit.

### 1) Environment setup (Windows PowerShell)

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `xgboost` fails to install on your machine, you can temporarily skip it:

```bash
pip install -r requirements.txt --no-deps
pip install numpy pandas scikit-learn streamlit joblib requests matplotlib seaborn
```

### 2) Train models

```bash
python -m src.train --n_iter 25 --cv_splits 5
```

This will:
- Download the dataset to `data/banknote_authentication.csv` if missing
- Train Random Forest and XGBoost with RandomizedSearchCV
- Evaluate on a stratified test split
- Save the best model to `models/best_model.pkl`
- Save metrics and EDA summary to `models/metrics.json`

Adjust knobs:

```bash
python -m src.train --n_iter 50 --cv_splits 10 --test_size 0.25 --random_state 123
```

### 3) Run the Streamlit app

```bash
streamlit run app/streamlit_app.py
```

The app:
- Loads `models/best_model.pkl`
- Provides interactive inputs for the 4 features
- Supports batch predictions via CSV upload
 
 If you see `ModuleNotFoundError: No module named 'src'`, make sure you run the command from the project root:
 
 ```bash
 # Run this from the folder that contains app/, src/, models/
 streamlit run app/streamlit_app.py
 ```
 
 The app includes a small bootstrap that adds the project root to `sys.path`, so sibling package `src` is importable.

### 4) Push to GitHub (Windows PowerShell)

First, ensure the trained model exists so the cloud app can load it:

```bash
python -m src.train
```

Then initialize Git, commit, and push to a new GitHub repo:

```bash
# From the project root
git init
git checkout -b main
git config user.name "YOUR NAME"
git config user.email "YOUR_EMAIL@example.com"

# Add everything (including models/best_model.pkl so cloud can run)
git add .
git commit -m "Banknote ML + Streamlit app"

# Create an empty GitHub repo (via web UI), then set origin and push:
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

Tip: The `.gitignore` ignores `data/` and your local `.venv/`, but not `models/`. Keep `models/best_model.pkl` tracked so Streamlit Cloud can load it.

### 5) Deploy on Streamlit Community Cloud

1. Go to `https://streamlit.io/cloud` and sign in with GitHub.
2. Click “New app”.
3. Select your repository and branch.
4. Set “Main file path” to `app/streamlit_app.py`.
5. Confirm Python dependencies are in `requirements.txt` (they are).
6. Click “Deploy”.

Notes:
- On each `git push` to the selected branch, Streamlit Cloud will auto-redeploy.
- If the app shows “Model file not found”, make sure `models/best_model.pkl` is committed and pushed.
- No secrets needed; the dataset auto-downloads at runtime.

### 6) Project structure

```
.
├── app/
│   └── streamlit_app.py
├── data/
│   └── banknote_authentication.csv  (auto-downloaded)
├── models/
│   ├── best_model.pkl               (created after training)
│   └── metrics.json                 (created after training)
├── src/
│   ├── data_utils.py
│   └── train.py
└── requirements.txt
```

### 7) Notes
- Primary metric: ROC AUC. We also report accuracy, precision, recall, F1.
- Trees do not need scaling, but a uniform preprocessing pipeline keeps things consistent.
- If you retrain and want to hot-reload in Streamlit, just stop and restart the app.


