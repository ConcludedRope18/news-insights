from pathlib import Path
import sys

import pandas as pd
import streamlit as st


# Allow imports from the src/ folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_PATH))


from youtube_collector import fetch_recent_channel_videos
from transcript_collector import add_transcripts_to_videos
from classifier_service import predict_video_categories
from deep_classifier_service import predict_video_categories_deep
from trend_detection import calculate_category_trends
from sentiment_service import predict_video_sentiments
from insight_summary import generate_insight_summary
from bertopic_service import run_bertopic_on_videos, format_topic_info


@st.cache_data(ttl=3600, show_spinner=False)
def cached_fetch_videos(channel_url: str, days_back: int, max_videos: int):
    """
    Cache YouTube metadata requests for 1 hour.
    This prevents Streamlit from repeatedly calling the YouTube API.
    """
    return fetch_recent_channel_videos(
        channel_url=channel_url,
        days_back=days_back,
        max_videos=max_videos
    )


@st.cache_data(ttl=3600, show_spinner=False)
def cached_add_transcripts(videos: list[dict]):
    """
    Cache transcript fetching for 1 hour.
    This helps avoid repeatedly requesting the same transcripts.

    The sleep_seconds delay is handled by add_transcripts_to_videos().
    If no sleep_seconds value is passed, it uses the default from that function.
    """
    return add_transcripts_to_videos(videos)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_predict_categories(videos: list[dict]):
    """
    Cache TF-IDF baseline topic predictions for 1 hour.
    """
    return predict_video_categories(videos)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_predict_categories_deep(videos: list[dict]):
    """
    Cache BiLSTM deep learning topic predictions for 1 hour.
    """
    return predict_video_categories_deep(videos)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_predict_sentiments(videos: list[dict]):
    """
    Cache experimental trained sentiment predictions for 1 hour.
    """
    return predict_video_sentiments(videos)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_run_bertopic(videos: list[dict]):
    """
    Cache BERTopic recurring theme detection for 1 hour.
    BERTopic can be slow, so caching avoids rerunning it unnecessarily.
    """
    return run_bertopic_on_videos(videos)


def apply_video_type_filter(df: pd.DataFrame, video_type_filter: str) -> pd.DataFrame:
    """
    Apply All videos / Normal videos only / Shorts only filter.
    """
    if "is_short" not in df.columns:
        return df

    if video_type_filter == "Normal videos only":
        return df[df["is_short"] == False]

    if video_type_filter == "Shorts only":
        return df[df["is_short"] == True]

    return df


def prepare_videos_without_transcripts(videos: list[dict], reason: str) -> list[dict]:
    """
    Add transcript-related fields when transcript fetching is disabled or skipped.
    """
    for video in videos:
        video["transcript"] = None
        video["has_transcript"] = False
        video["transcript_error"] = reason

    return videos


def prepare_videos_without_sentiment(videos: list[dict]) -> list[dict]:
    """
    Add sentiment-related fields when experimental sentiment analysis is disabled.
    """
    for video in videos:
        video["sentiment_label"] = "Disabled"
        video["sentiment_score"] = None
        video["sentiment_model_type"] = "Disabled"

    return videos


def classify_videos(videos: list[dict], topic_model_choice: str) -> list[dict]:
    """
    Classify videos using the selected topic model.
    """
    if topic_model_choice == "TF-IDF baseline":
        classified_videos = cached_predict_categories(videos)

        # Add this field so the table is consistent with the deep model.
        for video in classified_videos:
            video["topic_model_type"] = "TF-IDF baseline"

        return classified_videos

    classified_videos = cached_predict_categories_deep(videos)

    for video in classified_videos:
        video["topic_model_type"] = "BiLSTM deep learning"

    return classified_videos


def build_bertopic_summary_sentence(bertopic_topic_info) -> str | None:
    """
    Create a short sentence summarizing the top recurring themes found by BERTopic.

    This uses the overall BERTopic topic table, not per-video assignments.
    """
    if bertopic_topic_info is None or bertopic_topic_info.empty:
        return None

    topic_display_df = format_topic_info(bertopic_topic_info)

    if topic_display_df.empty or "Topic" not in topic_display_df.columns:
        return None

    # Ignore BERTopic outliers.
    topic_display_df = topic_display_df[topic_display_df["Topic"] != -1].copy()

    if topic_display_df.empty:
        return None

    if "Count" in topic_display_df.columns:
        topic_display_df = topic_display_df.sort_values("Count", ascending=False)

    theme_phrases = []

    for _, row in topic_display_df.head(3).iterrows():
        if "Representation" in topic_display_df.columns:
            representation = row.get("Representation", "")
        elif "Name" in topic_display_df.columns:
            representation = row.get("Name", "")
        else:
            representation = ""

        if isinstance(representation, list):
            representation = ", ".join(representation)

        representation = str(representation).strip()

        if representation:
            theme_phrases.append(representation)

    if not theme_phrases:
        return None

    if len(theme_phrases) == 1:
        themes_text = theme_phrases[0]
    elif len(theme_phrases) == 2:
        themes_text = f"{theme_phrases[0]} and {theme_phrases[1]}"
    else:
        themes_text = f"{theme_phrases[0]}, {theme_phrases[1]}, and {theme_phrases[2]}"

    return f"BERTopic detected recurring themes related to {themes_text}."


def build_summary_dataframe(df: pd.DataFrame, use_sentiment: bool) -> pd.DataFrame:
    """
    Prepare the dataframe passed to the rule-based summary generator.

    If sentiment is disabled, remove sentiment columns so the summary does not say
    that the dominant sentiment was 'Disabled'.
    """
    summary_df = df.copy()

    if not use_sentiment:
        sentiment_columns = [
            "sentiment_label",
            "sentiment_score",
            "sentiment_model_type",
        ]

        summary_df = summary_df.drop(
            columns=[column for column in sentiment_columns if column in summary_df.columns],
            errors="ignore"
        )

    return summary_df


st.set_page_config(
    page_title="YouTube News Insights",
    layout="wide"
)


st.title("YouTube News Insights")
st.write(
    "Analyze recent videos from a TV news YouTube channel using a trained news topic classifier."
)


if st.button("Clear cache"):
    st.cache_data.clear()
    st.session_state.clear()
    st.success("Cache cleared. Run the analysis again.")
    st.stop()


channel_url = st.text_input(
    "YouTube channel URL",
    value="https://www.youtube.com/@BBCNews"
)

time_window = st.selectbox(
    "Select time window",
    options=[
        ("Last 1 day", 1),
        ("Last 7 days", 7),
        ("Last 4 weeks", 28),
    ],
    format_func=lambda option: option[0]
)

max_videos = st.slider(
    "Maximum number of videos to analyze",
    min_value=3,
    max_value=15,
    value=5,
    step=1
)

use_transcripts = st.checkbox(
    "Fetch transcripts",
    value=False,
    help="Disable this while testing to avoid YouTube transcript rate limits."
)

use_bertopic = st.checkbox(
    "Detect recurring themes with BERTopic",
    value=False,
    help="Works best when transcript fetching is enabled. This may be slower."
)

use_sentiment = st.checkbox(
    "Run experimental sentiment analysis",
    value=False,
    help=(
        "Uses a trained deep learning model based on financial news sentiment. "
        "Results may be less reliable for general TV news."
    )
)

video_type_filter = st.selectbox(
    "Video type",
    options=[
        "All videos",
        "Normal videos only",
        "Shorts only",
    ],
    index=1
)

topic_model_choice = st.selectbox(
    "Topic classifier",
    options=[
        "TF-IDF baseline",
        "BiLSTM deep learning",
    ],
    index=1
)

analyze_button = st.button("Analyze channel")


if analyze_button:
    label, days_back = time_window
    bertopic_topic_info = None

    # Fetch more than the requested amount because some videos may be filtered out.
    fetch_limit = max_videos * 3

    with st.spinner("Fetching current-period videos from YouTube..."):
        videos = cached_fetch_videos(
            channel_url=channel_url,
            days_back=days_back,
            max_videos=fetch_limit
        )

    if not videos:
        st.warning("No videos found for the selected time period.")
        st.stop()

    raw_current_df = pd.DataFrame(videos)

    if "is_short" in raw_current_df.columns:
        shorts_count = int(raw_current_df["is_short"].sum())
        normal_count = int((~raw_current_df["is_short"]).sum())

        st.caption(
            f"Fetched {len(raw_current_df)} videos before filtering: "
            f"{normal_count} normal videos and {shorts_count} Shorts."
        )
    else:
        st.warning(
            "Video duration data is missing, so Shorts filtering cannot be applied. "
            "Clear the cache and run the analysis again."
        )

    current_df = apply_video_type_filter(raw_current_df, video_type_filter)

    if current_df.empty:
        st.warning("No videos match the selected video type filter.")
        st.stop()

    current_df = current_df.head(max_videos)
    current_videos = current_df.to_dict("records")

    st.success(f"Found {len(current_videos)} videos after applying filters.")

    if use_transcripts:
        with st.spinner("Fetching transcripts..."):
            current_videos = cached_add_transcripts(current_videos)
    else:
        current_videos = prepare_videos_without_transcripts(
            current_videos,
            reason="Transcript fetching disabled."
        )

    with st.spinner(f"Classifying current-period videos with {topic_model_choice}..."):
        current_videos = classify_videos(current_videos, topic_model_choice)

    if use_sentiment:
        with st.spinner("Predicting experimental sentiments for current-period videos..."):
            current_videos = cached_predict_sentiments(current_videos)
    else:
        current_videos = prepare_videos_without_sentiment(current_videos)

    if use_bertopic:
        if not use_transcripts:
            st.warning(
                "BERTopic recurring theme detection works best with transcripts. "
                "Enable transcript fetching to use this feature."
            )
        else:
            transcript_count_for_bertopic = sum(
                1 for video in current_videos
                if video.get("has_transcript")
            )

            if transcript_count_for_bertopic < 5:
                st.warning(
                    "BERTopic needs at least 5 videos with transcripts to detect useful recurring themes."
                )
            else:
                with st.spinner("Detecting recurring themes with BERTopic..."):
                    current_videos, bertopic_topic_info = cached_run_bertopic(current_videos)

    df = pd.DataFrame(current_videos)

    st.subheader("Summary")

    total_videos = len(df)
    videos_with_transcripts = int(df["has_transcript"].sum())
    most_common_category = df["predicted_category"].value_counts().idxmax()

    if use_sentiment and "sentiment_label" in df.columns:
        most_common_sentiment = df["sentiment_label"].value_counts().idxmax()
    else:
        most_common_sentiment = "Disabled"

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    col1.metric("Videos analyzed", total_videos)
    col2.metric("Videos with transcripts", videos_with_transcripts)
    col3.metric("Top category", most_common_category)

    if "is_short" in df.columns:
        selected_shorts = int(df["is_short"].sum())
        col4.metric("Shorts in result", selected_shorts)
    else:
        col4.metric("Shorts in result", "N/A")

    col5.metric("Dominant sentiment", most_common_sentiment)
    col6.metric("Topic model", topic_model_choice)

    st.subheader("Category distribution")

    category_counts = df["predicted_category"].value_counts()
    st.bar_chart(category_counts)

    if use_sentiment:
        st.subheader("Experimental sentiment distribution")

        sentiment_counts = df["sentiment_label"].value_counts()
        st.bar_chart(sentiment_counts)

        st.caption(
            "Sentiment analysis uses a trained deep learning model based on financial news. "
            "It is experimental for general TV news."
        )

    if bertopic_topic_info is not None and not bertopic_topic_info.empty:
        st.subheader("Detected recurring themes")

        topic_display_df = format_topic_info(bertopic_topic_info)

        # Hide outlier topic if present.
        if "Topic" in topic_display_df.columns:
            topic_display_df = topic_display_df[topic_display_df["Topic"] != -1]

        if topic_display_df.empty:
            st.info("BERTopic did not find clear recurring themes in the selected videos.")
        else:
            st.dataframe(
                topic_display_df,
                width="stretch"
            )

    st.subheader("Videos analyzed")

    display_columns = [
        "published_at",
        "title",
        "predicted_category",
        "category_confidence",
        "topic_model_type",
    ]

    if use_sentiment:
        display_columns.extend([
            "sentiment_label",
            "sentiment_score",
            "sentiment_model_type",
        ])

    display_columns.extend([
        "bertopic_topic_id",
        "bertopic_theme",
        "has_transcript",
        "transcript_error",
        "duration_seconds",
        "is_short",
        "url",
    ])

    display_columns = [col for col in display_columns if col in df.columns]

    display_df = df[display_columns].copy()

    if "category_confidence" in display_df.columns:
        display_df["category_confidence"] = display_df["category_confidence"].round(3)

    if "sentiment_score" in display_df.columns:
        display_df["sentiment_score"] = pd.to_numeric(
            display_df["sentiment_score"],
            errors="coerce"
        ).round(3)

    st.dataframe(
        display_df,
        width="stretch"
    )

    st.subheader("Category trend detection")

    st.write(
        f"Comparing the selected period ({label}) with the previous period of the same length."
    )

    trend_fetch_limit = 2000

    with st.spinner("Fetching previous-period videos for trend comparison..."):
        comparison_videos = cached_fetch_videos(
            channel_url=channel_url,
            days_back=days_back * 2,
            max_videos=trend_fetch_limit
        )

    if not comparison_videos:
        st.info("No previous-period videos found for trend comparison.")
        st.stop()

    comparison_df = pd.DataFrame(comparison_videos)

    if "published_at" in comparison_df.columns:
        temp_dates = pd.to_datetime(
            comparison_df["published_at"],
            utc=True,
            errors="coerce"
        )
        st.caption(
            f"Trend fetched date range: "
            f"{temp_dates.min()} to {temp_dates.max()}."
        )

    if "published_at" not in comparison_df.columns:
        st.info("Could not calculate trends because video publish dates are missing.")
        st.stop()

    comparison_df["published_at_dt"] = pd.to_datetime(
        comparison_df["published_at"],
        utc=True,
        errors="coerce"
    )

    comparison_df = comparison_df.dropna(subset=["published_at_dt"])

    now = pd.Timestamp.now(tz="UTC")
    current_start = now - pd.Timedelta(days=days_back)
    previous_start = now - pd.Timedelta(days=days_back * 2)

    previous_df = comparison_df[
        (comparison_df["published_at_dt"] >= previous_start)
        & (comparison_df["published_at_dt"] < current_start)
    ].copy()

    previous_df = apply_video_type_filter(previous_df, video_type_filter)

    if previous_df.empty:
        st.info("No videos found in the previous period after applying filters.")
        st.stop()

    previous_df = previous_df.head(max_videos)
    previous_videos = previous_df.to_dict("records")

    previous_videos = prepare_videos_without_transcripts(
        previous_videos,
        reason="Transcript fetching disabled for trend comparison."
    )

    with st.spinner(f"Classifying previous-period videos with {topic_model_choice}..."):
        previous_videos = classify_videos(previous_videos, topic_model_choice)

    previous_df = pd.DataFrame(previous_videos)

    trend_df = calculate_category_trends(
        current_df=df,
        previous_df=previous_df
    )

    st.subheader("Insight summary")

    summary_df = build_summary_dataframe(
        df=df,
        use_sentiment=use_sentiment
    )

    summary_text = generate_insight_summary(
        current_df=summary_df,
        trend_df=trend_df,
        selected_period_label=label,
        video_type_filter=video_type_filter,
        topic_model_choice=topic_model_choice
    )

    bertopic_summary_sentence = build_bertopic_summary_sentence(bertopic_topic_info)

    if bertopic_summary_sentence is not None:
        summary_text = f"{summary_text} {bertopic_summary_sentence}"

    st.write(summary_text)

    display_trend_df = trend_df.copy()

    if "percent_change" in display_trend_df.columns:
        display_trend_df["percent_change"] = display_trend_df["percent_change"].apply(
            lambda value: "New" if pd.isna(value) else f"{value:.1f}%"
        )

    st.dataframe(
        display_trend_df,
        width="stretch"
    )