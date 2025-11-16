import os
from typing import Tuple, Optional

import pandas as pd
import requests


UCI_MIRROR_RAW = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/banknote_authentication.csv"
DEFAULT_DATA_PATH = os.path.join("data", "banknote_authentication.csv")


def ensure_dir(path: str) -> None:
	"""Create parent directory if it doesn't exist."""
	os.makedirs(os.path.dirname(path), exist_ok=True)


def download_banknote_dataset(target_path: str = DEFAULT_DATA_PATH) -> str:
	"""
	Download the Banknote Authentication dataset to the given path.
	Returns the file path.
	"""
	ensure_dir(target_path)
	resp = requests.get(UCI_MIRROR_RAW, timeout=30)
	resp.raise_for_status()
	with open(target_path, "wb") as f:
		f.write(resp.content)
	return target_path


def load_banknote_data(
	target_path: str = DEFAULT_DATA_PATH,
	auto_download: bool = True
) -> pd.DataFrame:
	"""
	Load the Banknote Authentication dataset as a pandas DataFrame.
	If the file does not exist and auto_download is True, it will be downloaded.
	"""
	if not os.path.exists(target_path):
		if auto_download:
			download_banknote_dataset(target_path)
		else:
			raise FileNotFoundError(
				f"Dataset not found at {target_path} and auto_download=False"
			)
	df = pd.read_csv(target_path)
	# Expected columns: variance,skewness,curtosis,entropy,class
	expected = {"variance", "skewness", "curtosis", "entropy", "class"}
	if not expected.issubset(set(df.columns)):
		# If the file lacks headers, add them.
		df = pd.read_csv(target_path, header=None)
		df.columns = ["variance", "skewness", "curtosis", "entropy", "class"]
	return df


def basic_eda(df: pd.DataFrame) -> dict:
	"""
	Return a lightweight EDA summary dictionary:
	- shape, dtypes, missing counts, class balance, descriptive stats.
	"""
	summary = {
		"shape": df.shape,
		"dtypes": {c: str(t) for c, t in df.dtypes.items()},
		"missing_values": df.isna().sum().to_dict(),
		"class_balance": df["class"].value_counts().to_dict(),
		"describe": df.describe().to_dict(),
	}
	return summary


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
	"""Split the dataframe into features X and target y."""
	X = df.drop(columns=["class"])
	y = df["class"].astype(int)
	return X, y


