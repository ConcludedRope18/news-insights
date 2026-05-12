import pandas as pd


def calculate_category_trends(
    current_df: pd.DataFrame,
    previous_df: pd.DataFrame,
    category_column: str = "predicted_category"
) -> pd.DataFrame:

    current_counts = current_df[category_column].value_counts()
    previous_counts = previous_df[category_column].value_counts()

    all_categories = sorted(set(current_counts.index) | set(previous_counts.index))

    rows = []

    for category in all_categories:
        current_count = int(current_counts.get(category, 0))
        previous_count = int(previous_counts.get(category, 0))

        change = current_count - previous_count

        if previous_count == 0:
            if current_count == 0:
                percent_change = 0
                trend_label = "No change"
            else:
                percent_change = None
                trend_label = "New/increased"
        else:
            percent_change = (change / previous_count) * 100

            if change > 0:
                trend_label = "Increased"
            elif change < 0:
                trend_label = "Decreased"
            else:
                trend_label = "No change"

        rows.append({
            "category": category,
            "current_count": current_count,
            "previous_count": previous_count,
            "change": change,
            "percent_change": percent_change,
            "trend_label": trend_label
        })

    trend_df = pd.DataFrame(rows)

    # Sort by biggest absolute change first
    trend_df["abs_change"] = trend_df["change"].abs()
    trend_df = trend_df.sort_values("abs_change", ascending=False)
    trend_df = trend_df.drop(columns=["abs_change"])

    return trend_df