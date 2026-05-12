from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "financial_news_sentiment.csv"


def main():
    df = pd.read_csv(
        DATA_PATH,
        encoding="latin1",
        header=None,
        names=["sentiment", "text"]
    )

    print("Dataset shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nSentiment distribution:")
    print(df["sentiment"].value_counts())


if __name__ == "__main__":
    main()