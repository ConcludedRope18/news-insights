import re

import pandas as pd
from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from umap import UMAP
from hdbscan import HDBSCAN


def build_topic_text(video: dict, max_chars: int = 1200) -> str:
    title = video.get("title", "") or ""
    description = video.get("description", "") or ""
    transcript = video.get("transcript", "") or ""

    text = f"{title} {description} {transcript}".strip()

    # Lowercase for more consistent topic keywords
    text = text.lower()

    # Remove hashtags but keep the word content.
    # Example: "#BBCNews" becomes " bbcnews"
    text = text.replace("#", " ")

    # Remove URLs
    text = re.sub(r"http\S+|www\.\S+", " ", text)

    # Remove common channel/source terms that repeat in almost every title
    removable_terms = [
        "bbc news",
        "bbcnews",
        "bbc",
        "global news podcast",
        "newscast",
        "news",
    ]

    for term in removable_terms:
        text = text.replace(term, " ")

    # Replace punctuation with spaces, but keep letters/numbers
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Remove standalone numbers.
    # Example: "13,000 flights" can otherwise produce noisy terms like "000 flights".
    text = re.sub(r"\b\d+\b", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text[:max_chars]


def create_bertopic_model() -> BERTopic:
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

    custom_stop_words = list(
        ENGLISH_STOP_WORDS.union(
            {
                # Channel/source words
                "bbc",
                "bbcnews",
                "news",
                "newscast",
                "podcast",
                "global",

                # Generic YouTube/news title words
                "watch",
                "video",
                "live",
                "latest",
                "breaking",
                "explained",
                "inside",

                # Common reporting verbs
                "say",
                "says",
                "said",
                "told",
                "tells",
                "warn",
                "warns",
                "claim",
                "claims",

                # Generic words that often appear in headlines
                "new",
                "just",
                "people",
                "world",
                "uk",
                "us",
            }
        )
    )

    vectorizer_model = CountVectorizer(
        stop_words=custom_stop_words,
        ngram_range=(1, 2),
        min_df=1,
    )

    # UMAP controls how embeddings are compressed before clustering.
    # Smaller n_neighbors focuses more on local similarity, which is useful
    # for small batches of YouTube videos.
    umap_model = UMAP(
        n_neighbors=8,
        n_components=5,
        min_dist=0.0,
        metric="cosine",
        random_state=42,
    )

    # HDBSCAN forms clusters and can mark unrelated documents as outliers (-1).
    hdbscan_model = HDBSCAN(
        min_cluster_size=2,
        min_samples=2,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    representation_model = KeyBERTInspired()

    topic_model = BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
        calculate_probabilities=False,
        verbose=False,
    )

    return topic_model


def run_bertopic_on_videos(videos: list[dict]) -> tuple[list[dict], pd.DataFrame]:
    if len(videos) < 5:
        updated_videos = []

        for video in videos:
            video_copy = video.copy()
            video_copy["bertopic_topic_id"] = None
            video_copy["bertopic_keywords"] = "Not enough videos"
            video_copy["bertopic_theme"] = "Not enough videos"
            updated_videos.append(video_copy)

        topic_info = pd.DataFrame(
            columns=["Topic", "Count", "Name", "Representation"]
        )

        return updated_videos, topic_info

    docs = [build_topic_text(video) for video in videos]

    valid_docs = []
    valid_indices = []

    for index, doc in enumerate(docs):
        if doc.strip():
            valid_docs.append(doc)
            valid_indices.append(index)

    if len(valid_docs) < 5:
        updated_videos = []

        for video in videos:
            video_copy = video.copy()
            video_copy["bertopic_topic_id"] = None
            video_copy["bertopic_keywords"] = "Not enough valid text"
            video_copy["bertopic_theme"] = "Not enough valid text"
            updated_videos.append(video_copy)

        topic_info = pd.DataFrame(
            columns=["Topic", "Count", "Name", "Representation"]
        )

        return updated_videos, topic_info

    topic_model = create_bertopic_model()

    topics, _ = topic_model.fit_transform(valid_docs)

    topic_info = topic_model.get_topic_info()

    updated_videos = [video.copy() for video in videos]

    total_valid_docs = len(valid_docs)

    # Counts how many videos are assigned to each topic.
    topic_counts = pd.Series(topics).value_counts().to_dict()

    for original_index, topic_id in zip(valid_indices, topics):
        topic_words = topic_model.get_topic(topic_id)
        topic_count = topic_counts.get(topic_id, 0)

        # If one topic contains most of the selected videos, it is probably too broad.
        # Label it honestly instead of pretending it is a meaningful specific theme.
        is_mixed_large_topic = (
            topic_id != -1
            and total_valid_docs >= 15
            and topic_count / total_valid_docs > 0.80
        )

        if topic_id == -1:
            keywords = "Outlier / no clear topic"
            theme = "Outlier / no clear topic"

        elif is_mixed_large_topic:
            if topic_words:
                top_words = [word for word, score in topic_words[:5]]
                keywords = ", ".join(top_words)
            else:
                keywords = "Mixed topic"

            theme = "Mixed / no specific recurring theme"

        elif topic_words:
            top_words = [word for word, score in topic_words[:5]]
            keywords = ", ".join(top_words)
            theme = keywords

        else:
            keywords = "No keywords"
            theme = "No keywords"

        updated_videos[original_index]["bertopic_topic_id"] = int(topic_id)
        updated_videos[original_index]["bertopic_keywords"] = keywords
        updated_videos[original_index]["bertopic_theme"] = theme

    # Add fallback values for invalid/empty documents
    for index, video in enumerate(updated_videos):
        if "bertopic_topic_id" not in video:
            video["bertopic_topic_id"] = None
            video["bertopic_keywords"] = "No valid text"
            video["bertopic_theme"] = "No valid text"

    return updated_videos, topic_info


def format_topic_info(topic_info: pd.DataFrame) -> pd.DataFrame:
    if topic_info.empty:
        return topic_info

    display_df = topic_info.copy()

    columns_to_keep = [
        column for column in ["Topic", "Count", "Name", "Representation"]
        if column in display_df.columns
    ]

    display_df = display_df[columns_to_keep]

    if "Representation" in display_df.columns:
        display_df["Representation"] = display_df["Representation"].apply(
            lambda value: ", ".join(value) if isinstance(value, list) else value
        )

    return display_df