import argparse
import json
import os
from typing import Dict, Any, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
	accuracy_score,
	f1_score,
	precision_score,
	recall_score,
	roc_auc_score,
	classification_report,
	roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from .data_utils import load_banknote_data, basic_eda, split_features_target, DEFAULT_DATA_PATH


def build_pipelines() -> Dict[str, Pipeline]:
	"""
	Create pipelines for RandomForest and XGBoost.
	Although trees don't require scaling, using a common preprocessing step keeps interfaces consistent.
	"""
	numeric_features = ["variance", "skewness", "curtosis", "entropy"]
	preprocess = ColumnTransformer(
		transformers=[("num", StandardScaler(with_mean=True, with_std=True), numeric_features)],
		remainder="drop",
	)

	rf = RandomForestClassifier(random_state=42, n_jobs=-1)
	xgb = XGBClassifier(
		random_state=42,
		n_estimators=300,
		learning_rate=0.1,
		max_depth=5,
		subsample=1.0,
		colsample_bytree=1.0,
		eval_metric="logloss",
		tree_method="hist",
		n_jobs=-1,
	)

	pipelines = {
		"random_forest": Pipeline(steps=[("preprocess", preprocess), ("clf", rf)]),
		"xgboost": Pipeline(steps=[("preprocess", preprocess), ("clf", xgb)]),
	}
	return pipelines


def param_distributions() -> Dict[str, Dict[str, Any]]:
	return {
		"random_forest": {
			"clf__n_estimators": [100, 200, 400, 800],
			"clf__max_depth": [None, 4, 6, 8, 12, 16],
			"clf__min_samples_split": [2, 5, 10],
			"clf__min_samples_leaf": [1, 2, 4],
			"clf__max_features": ["sqrt", "log2", None],
			"clf__bootstrap": [True, False],
		},
		"xgboost": {
			"clf__n_estimators": [150, 300, 500, 800],
			"clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
			"clf__max_depth": [3, 4, 5, 6, 8],
			"clf__subsample": [0.7, 0.85, 1.0],
			"clf__colsample_bytree": [0.7, 0.85, 1.0],
			"clf__reg_lambda": [0.5, 1.0, 2.0, 3.0],
		},
	}


def evaluate_model(clf, X_test, y_test) -> Dict[str, Any]:
	y_pred = clf.predict(X_test)
	y_proba = getattr(clf, "predict_proba")(X_test)[:, 1]
	metrics = {
		"accuracy": float(accuracy_score(y_test, y_pred)),
		"precision": float(precision_score(y_test, y_pred)),
		"recall": float(recall_score(y_test, y_pred)),
		"f1": float(f1_score(y_test, y_pred)),
		"roc_auc": float(roc_auc_score(y_test, y_proba)),
		"classification_report": classification_report(y_test, y_pred, digits=4),
	}
	fpr, tpr, thresholds = roc_curve(y_test, y_proba)
	metrics["roc_curve"] = {
		"fpr": fpr.tolist(),
		"tpr": tpr.tolist(),
		"thresholds": thresholds.tolist(),
	}
	return metrics


def train_models(
	random_state: int = 42,
	test_size: float = 0.2,
	cv_splits: int = 5,
	n_iter: int = 25,
	data_path: str = DEFAULT_DATA_PATH,
) -> Tuple[Pipeline, Dict[str, Any]]:
	# Load and split data
	df = load_banknote_data(data_path, auto_download=True)
	X, y = split_features_target(df)
	X_train, X_test, y_train, y_test = train_test_split(
		X, y, test_size=test_size, stratify=y, random_state=random_state
	)

	# Pipelines and params
	pipes = build_pipelines()
	params = param_distributions()
	cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

	results: Dict[str, Any] = {"eda": basic_eda(df)}
	best_overall = None
	best_name = None
	best_test_auc = -np.inf

	for name, pipe in pipes.items():
		search = RandomizedSearchCV(
			pipe,
			params[name],
			n_iter=n_iter,
			scoring="roc_auc",
			cv=cv,
			n_jobs=-1,
			random_state=random_state,
			refit=True,
			verbose=0,
		)
		search.fit(X_train, y_train)
		best_model = search.best_estimator_

		metrics = evaluate_model(best_model, X_test, y_test)
		results[name] = {
			"best_params": search.best_params_,
			"best_cv_score": float(search.best_score_),
			"test_metrics": metrics,
		}

		if metrics["roc_auc"] > best_test_auc:
			best_test_auc = metrics["roc_auc"]
			best_overall = best_model
			best_name = name

	assert best_overall is not None and best_name is not None
	results["winner"] = {"model": best_name, "test_roc_auc": best_test_auc}
	return best_overall, results


def save_artifacts(model: Pipeline, results: Dict[str, Any], out_dir: str = "models") -> None:
	os.makedirs(out_dir, exist_ok=True)
	model_path = os.path.join(out_dir, "best_model.pkl")
	joblib.dump(model, model_path)
	with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
		json.dump(results, f, indent=2)
	print(f"Saved model to {model_path}")


def main():
	parser = argparse.ArgumentParser(description="Train Banknote Authentication models.")
	parser.add_argument("--random_state", type=int, default=42)
	parser.add_argument("--test_size", type=float, default=0.2)
	parser.add_argument("--cv_splits", type=int, default=5)
	parser.add_argument("--n_iter", type=int, default=25, help="RandomizedSearch iterations per model")
	parser.add_argument("--data_path", type=str, default=DEFAULT_DATA_PATH)
	parser.add_argument("--out_dir", type=str, default="models")
	args = parser.parse_args()

	best_model, results = train_models(
		random_state=args.random_state,
		test_size=args.test_size,
		cv_splits=args.cv_splits,
		n_iter=args.n_iter,
		data_path=args.data_path,
	)
	save_artifacts(best_model, results, out_dir=args.out_dir)
	print(json.dumps(results.get("winner", {}), indent=2))


if __name__ == "__main__":
	main()


