import os
import pandas as pd
from datetime import datetime

DATA_PATH = os.path.join(os.path.dirname(__file__), "data")
WATCHLIST_CSV = os.path.join(DATA_PATH, "sanctions_list.csv")
REVIEWS_CSV = os.path.join(DATA_PATH, "reviews.csv")


def load_watchlist(csv_path: str = WATCHLIST_CSV) -> pd.DataFrame:
    """Load the sanctions watchlist CSV and do basic cleaning."""
    df = pd.read_csv(csv_path)
    # Normalize basic fields
    df["Name_clean"] = df["Name"].astype(str).str.strip()
    # Expand aliases into lists for easier matching; keep original formatting too
    df["Aliases_list"] = df["Aliases"].fillna("").astype(str).apply(
        lambda s: [a.strip() for a in s.replace(";", ",").split(",") if a.strip()]
    )
    return df


def save_review(review: dict, csv_path: str = REVIEWS_CSV) -> None:
    """Append a manual review (True Positive / False Positive) to reviews CSV."""
    row = {
        "timestamp": datetime.utcnow().isoformat(),
        "input_name": review.get("input_name"),
        "input_dob": review.get("input_dob"),
        "watch_name": review.get("watch_name"),
        "watch_dob": review.get("watch_dob"),
        "score": review.get("score"),
        "decision": review.get("decision"),
        "evidence": review.get("evidence"),
    }
    # Append to CSV (create if not exists)
    df = pd.DataFrame([row])
    header = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode="a", index=False, header=header)


def load_reviews(csv_path: str = REVIEWS_CSV) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        return pd.DataFrame(columns=["timestamp", "input_name", "input_dob", "watch_name", "watch_dob", "score", "decision", "evidence"])
    return pd.read_csv(csv_path)
