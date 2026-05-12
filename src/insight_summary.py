import pandas as pd


def get_top_category(df: pd.DataFrame) -> tuple[str, int] | tuple[None, int]:
    if df.empty or "predicted_category" not in df.columns:
        return None, 0

    category_counts = df["predicted_category"].value_counts()

    if category_counts.empty:
        return None, 0

    top_category = category_counts.index[0]
    top_count = int(category_counts.iloc[0])

    return top_category, top_count


def get_dominant_sentiment(df: pd.DataFrame) -> tuple[str, int] | tuple[None, int]:
    if df.empty or "sentiment_label" not in df.columns:
        return None, 0

    sentiment_counts = df["sentiment_label"].value_counts()

    if sentiment_counts.empty:
        return None, 0

    top_sentiment = sentiment_counts.index[0]
    top_count = int(sentiment_counts.iloc[0])

    return top_sentiment, top_count


def get_largest_increase(trend_df: pd.DataFrame) -> dict | None:
    if trend_df is None or trend_df.empty or "change" not in trend_df.columns:
        return None

    increased = trend_df[trend_df["change"] > 0].sort_values(
        "change",
        ascending=False
    )

    if increased.empty:
        return None

    return increased.iloc[0].to_dict()


def get_largest_decrease(trend_df: pd.DataFrame) -> dict | None:
    if trend_df is None or trend_df.empty or "change" not in trend_df.columns:
        return None

    decreased = trend_df[trend_df["change"] < 0].sort_values(
        "change",
        ascending=True
    )

    if decreased.empty:
        return None

    return decreased.iloc[0].to_dict()


def generate_insight_summary(
    current_df: pd.DataFrame,
    trend_df: pd.DataFrame | None,
    selected_period_label: str,
    video_type_filter: str,
    topic_model_choice: str,
) -> str:
    if current_df.empty:
        return "No videos were analyzed for the selected period."

    total_videos = len(current_df)

    top_category, top_category_count = get_top_category(current_df)
    dominant_sentiment, sentiment_count = get_dominant_sentiment(current_df)

    transcript_count = 0
    if "has_transcript" in current_df.columns:
        transcript_count = int(current_df["has_transcript"].sum())

    shorts_count = 0
    if "is_short" in current_df.columns:
        shorts_count = int(current_df["is_short"].sum())

    summary_parts = []

    summary_parts.append(
        f"During {selected_period_label.lower()}, the app analyzed {total_videos} videos "
        f"matching the selected filter: {video_type_filter.lower()}."
    )

    if top_category is not None:
        summary_parts.append(
            f"The most common broad topic category was {top_category}, "
            f"appearing in {top_category_count} out of {total_videos} videos."
        )

    if dominant_sentiment is not None:
        summary_parts.append(
            f"The dominant sentiment label was {dominant_sentiment}, "
            f"appearing in {sentiment_count} videos."
        )

    summary_parts.append(
        f"The analysis used the {topic_model_choice} topic classifier."
    )

    if transcript_count > 0:
        summary_parts.append(
            f"Transcripts were available for {transcript_count} of the analyzed videos."
        )
    else:
        summary_parts.append(
            "No transcripts were used for this analysis, so the topic and sentiment predictions "
            "were based mainly on video titles and descriptions."
        )

    if video_type_filter == "All videos":
        summary_parts.append(
            f"The selected results included {shorts_count} Shorts."
        )

    largest_increase = get_largest_increase(trend_df)
    largest_decrease = get_largest_decrease(trend_df)

    if largest_increase is not None:
        summary_parts.append(
            f"Compared with the previous period, {largest_increase['category']} showed "
            f"the largest increase, rising from {largest_increase['previous_count']} "
            f"to {largest_increase['current_count']} videos."
        )
    else:
        summary_parts.append(
            "No category showed an increase compared with the previous period."
        )

    if largest_decrease is not None:
        summary_parts.append(
            f"The largest decrease was in {largest_decrease['category']}, falling from "
            f"{largest_decrease['previous_count']} to {largest_decrease['current_count']} videos."
        )
    else:
        summary_parts.append(
            "No category showed a decrease compared with the previous period."
        )

    return " ".join(summary_parts)