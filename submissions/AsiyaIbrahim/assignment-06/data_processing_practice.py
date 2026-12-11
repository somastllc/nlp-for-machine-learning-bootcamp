from pathlib import Path
import pandas as pd

BASE = Path(__file__).resolve().parent

def find_data_dir():
    for folder in (BASE, *BASE.parents):
        candidate = folder / "dataset" / "hotel_reviews.csv"
        if candidate.exists():
            return candidate.parent
    return BASE / "dataset"

DATA = find_data_dir()
RAW = DATA / "hotel_reviews.csv"
CLEAN = DATA / "clean_hotel_reviews_practice.csv"


def heading(number, title):
    print(f"\n=== PROCESSING TASK {number}: {title} ===")


def main():
    if not RAW.exists():
        raise FileNotFoundError(f"Missing dataset: {RAW}\nDownload dataset/hotel_reviews.csv from the course GitHub repository.")
    df = pd.read_csv(RAW)
    required = {"Positive_Review", "Negative_Review", "Reviewer_Score"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {sorted(missing_cols)}")

    heading(1, "EXPLORE RAW HOTEL REVIEWS")
    print("Initial rows:", len(df))
    print("Columns:", df.columns.tolist())
    print("Missing values by column:")
    print(df.isna().sum().to_string())
    print("Score summary:")
    print(df["Reviewer_Score"].describe().round(3).to_string())
    print("Different score values:", df["Reviewer_Score"].nunique())
    print("Mean score:", round(df["Reviewer_Score"].mean(), 4))

    # The website uses a placeholder rather than the guest's own words.
    for col in ("Positive_Review", "Negative_Review"):
        df[col] = df[col].fillna("").astype(str).str.strip()
    positive_placeholder = int(df["Positive_Review"].eq("No Positive").sum())
    negative_placeholder = int(df["Negative_Review"].eq("No Negative").sum())
    print("No Positive placeholders:", positive_placeholder)
    print("No Negative placeholders:", negative_placeholder)

    heading(2, "CLEAN AND SAVE REVIEWS")
    print("Before cleaning:", len(df))
    df["Positive_Review"] = df["Positive_Review"].replace("No Positive", "")
    df["Negative_Review"] = df["Negative_Review"].replace("No Negative", "")
    print("After removing placeholder text:", len(df))

    # Mark positive/negative sides so the model can still know the type of comment.
    # The assignment only requires joining both fields; no original labels are added.
    df["text"] = df["Positive_Review"] + " " + df["Negative_Review"]
    print("After joining text:", len(df))

    before_spaces = int((df["text"] != df["text"].str.split().str.join(" ")).sum())
    df["text"] = df["text"].str.split().str.join(" ")
    print("After normalizing whitespace:", len(df))
    print("Rows with spacing changed:", before_spaces)

    old = len(df)
    df = df.loc[df["text"].ne("")].copy()
    print("After dropping empty text:", len(df), "| removed:", old - len(df))

    old = len(df)
    df = df.dropna(subset=["Reviewer_Score"])
    print("After dropping missing scores:", len(df), "| removed:", old - len(df))

    old = len(df)
    df = df.drop_duplicates(subset=["text"], keep="first")
    print("After removing duplicate review text:", len(df), "| removed:", old - len(df))

    result = df[["text", "Reviewer_Score"]].rename(columns={"Reviewer_Score": "score"})
    CLEAN.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(CLEAN, index=False)
    print("Clean rows:", len(result))
    print("Final mean score:", round(result["score"].mean(), 4))
    print("Saved cleaned file:", CLEAN)


if __name__ == "__main__":
    main()
