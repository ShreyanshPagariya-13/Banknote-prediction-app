import json
import os
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path so 'src' is importable when run via Streamlit
import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
	sys.path.insert(0, str(_ROOT))

from src.data_utils import load_banknote_data, DEFAULT_DATA_PATH


@st.cache_resource
def load_model(model_path: str = "models/best_model.pkl"):
	if not os.path.exists(model_path):
		st.error("Model file not found. Please run the training script first.")
		return None
	return joblib.load(model_path)


@st.cache_data
def get_feature_stats(data_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
	df = load_banknote_data(data_path, auto_download=True)
	return df.describe()


def _render_batch_predictions(model, df_features: pd.DataFrame) -> None:
	required = ["variance", "skewness", "curtosis", "entropy"]
	missing = [c for c in required if c not in df_features.columns]
	if missing:
		st.error(f"Missing columns: {missing}")
		return
	probas = model.predict_proba(df_features[required])[:, 1]
	preds = (probas >= 0.5).astype(int)
	out = df_features.copy()
	out["proba_genuine"] = probas
	out["pred_class"] = preds
	st.dataframe(out.head(50))
	st.download_button(
		"Download predictions",
		data=out.to_csv(index=False).encode("utf-8"),
		file_name="predictions.csv",
		mime="text/csv",
	)


def main():
	st.set_page_config(page_title="Banknote Authentication", page_icon="💵", layout="centered")
	st.title("Banknote Authentication — RandomForest/XGBoost")
	st.write(
		"Enter the four wavelet transform image features to predict whether a banknote is genuine (1) or forged (0)."
	)

	model = load_model()
	stats = get_feature_stats()

	if model is None:
		st.stop()

	# Build inputs based on data stats to guide ranges
	def_range = lambda feature: (
		float(stats.loc["min", feature]),
		float(stats.loc["max", feature]),
		float(stats.loc["50%", feature]),
	)
	vmin, vmax, vdefault = def_range("variance")
	smin, smax, sdefault = def_range("skewness")
	cmin, cmax, cdefault = def_range("curtosis")
	emin, emax, edefault = def_range("entropy")

	with st.form("predict_form"):
		col1, col2 = st.columns(2)
		with col1:
			variance = st.number_input("variance", value=vdefault, min_value=vmin, max_value=vmax, step=0.1, format="%.4f")
			curtosis = st.number_input("curtosis", value=cdefault, min_value=cmin, max_value=cmax, step=0.1, format="%.4f")
		with col2:
			skewness = st.number_input("skewness", value=sdefault, min_value=smin, max_value=smax, step=0.1, format="%.4f")
			entropy = st.number_input("entropy", value=edefault, min_value=emin, max_value=emax, step=0.1, format="%.4f")
		submit = st.form_submit_button("Predict")

	if submit:
		X = pd.DataFrame(
			[{"variance": variance, "skewness": skewness, "curtosis": curtosis, "entropy": entropy}]
		)
		proba = float(model.predict_proba(X)[:, 1][0])
		pred = int(proba >= 0.5)
		st.metric("Predicted class (threshold 0.5)", f"{pred}")
		st.progress(proba)
		st.caption(f"Probability of genuine (class=1): {proba:.4f}")

	st.divider()
	st.subheader("Batch predictions (CSV)")
	st.write("Choose a built-in sample or upload your own CSV.")
	source = st.radio("Source", ["Sample cases", "Upload CSV"], horizontal=True)

	if source == "Sample cases":
		df_full = load_banknote_data(DEFAULT_DATA_PATH, auto_download=True)
		option = st.selectbox(
			"Sample to score",
			[
				"Random 20 rows",
				"First 20 rows",
				"Forged only (class=0), up to 20 rows",
				"Genuine only (class=1), up to 20 rows",
			],
		)
		if option == "Random 20 rows":
			df_sample = df_full.sample(n=min(20, len(df_full)), random_state=42)
		elif option == "First 20 rows":
			df_sample = df_full.head(20)
		elif option.startswith("Forged"):
			df_sample = df_full[df_full["class"] == 0].head(20)
		else:
			df_sample = df_full[df_full["class"] == 1].head(20)

		# Only pass features to the predictor; keep a copy to show class if present
		st.caption("Preview of sample rows")
		st.dataframe(df_sample.head(10))
		if st.button("Predict on selected sample"):
			_render_batch_predictions(model, df_sample[["variance", "skewness", "curtosis", "entropy"]])

	else:
		st.write("Upload a CSV with columns: variance, skewness, curtosis, entropy")
		uploaded = st.file_uploader("CSV file", type=["csv"])
		if uploaded is not None:
			try:
				df = pd.read_csv(uploaded)
				_render_batch_predictions(model, df)
			except Exception as e:
				st.error(f"Failed to score file: {e}")


if __name__ == "__main__":
	main()


