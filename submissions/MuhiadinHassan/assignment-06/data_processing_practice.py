"""Explore and clean the hotel review CSV for Assignment 6."""
from pathlib import Path
import csv
import re
import sys

INPUT = Path("dataset/hotel_reviews.csv")
OUTPUT = Path("dataset/clean_hotel_reviews_practice.csv")

def main():
    print("=" * 72)
    print("ASSIGNMENT 6 | PART B | HOTEL REVIEW EXPLORATION AND CLEANING")
    print("=" * 72)
    if not INPUT.exists():
        sys.exit(f"Missing input file: {INPUT}. Download the course hotel_reviews.csv and put it in dataset/.")
    with INPUT.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"Reviewer_Score", "Negative_Review", "Positive_Review"}
        if not required.issubset(reader.fieldnames or []):
            sys.exit(f"CSV must contain columns: {', '.join(sorted(required))}")
        rows = list(reader)
    print("\n[1] Initial data exploration")
    print(f"Rows: {len(rows):,}")
    missing = {name: sum(not (r.get(name) or "").strip() for r in rows) for name in (reader.fieldnames or [])}
    print(f"Missing values by column: {missing}")
    print(f"'No Negative' placeholders: {sum((r.get('Negative_Review') or '').strip() == 'No Negative' for r in rows):,}")
    print(f"'No Positive' placeholders: {sum((r.get('Positive_Review') or '').strip() == 'No Positive' for r in rows):,}")
    scores = [float(r["Reviewer_Score"]) for r in rows if (r.get("Reviewer_Score") or "").strip()]
    print(f"Reviewer_Score count: {len(scores):,}; distinct values: {len(set(scores))}")
    print(f"Reviewer_Score summary: min={min(scores):.2f}, mean={sum(scores)/len(scores):.4f}, median={sorted(scores)[len(scores)//2]:.2f}, max={max(scores):.2f}")

    print("\n[2] Cleaning steps")
    no_placeholders = [r for r in rows if (r.get("Negative_Review") or "").strip() != "No Negative" or (r.get("Positive_Review") or "").strip() != "No Positive"]
    print(f"After removing rows where both fields are placeholders: {len(no_placeholders):,}")
    cleaned = []
    for r in no_placeholders:
        neg = "" if (r.get("Negative_Review") or "").strip() == "No Negative" else (r.get("Negative_Review") or "")
        pos = "" if (r.get("Positive_Review") or "").strip() == "No Positive" else (r.get("Positive_Review") or "")
        review = re.sub(r"\s+", " ", f"{neg} {pos}").strip()
        score = (r.get("Reviewer_Score") or "").strip()
        if review and score:
            cleaned.append({"review": review, "Reviewer_Score": score})
    print(f"After joining text, normalizing whitespace, and removing empty reviews: {len(cleaned):,}")
    unique = []
    seen = set()
    for r in cleaned:
        key = (r["review"], r["Reviewer_Score"])
        if key not in seen:
            seen.add(key)
            unique.append(r)
    print(f"After removing duplicate review/score rows: {len(unique):,}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["review", "Reviewer_Score"])
        writer.writeheader()
        writer.writerows(unique)
    print(f"Saved cleaned data: {OUTPUT}")

if __name__ == "__main__":
    main()
