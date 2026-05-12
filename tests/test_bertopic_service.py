from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_PATH))


from youtube_collector import fetch_recent_channel_videos
from transcript_collector import add_transcripts_to_videos
from classifier_service import predict_video_categories
from bertopic_service import run_bertopic_on_videos, format_topic_info


def main():
    channel_url = "https://www.youtube.com/@BBCNews"

    print("Fetching videos...")

    # Fetch more than 10 because some of the latest uploads may be Shorts.
    videos = fetch_recent_channel_videos(
        channel_url=channel_url,
        days_back=7,
        max_videos=50
    )

    print(f"Fetched {len(videos)} videos before filtering.")

    # Remove Shorts.
    normal_videos = [
        video for video in videos
        if not video.get("is_short", False)
    ]

    print(f"Normal videos after removing Shorts: {len(normal_videos)}")

    # Keep only 10 normal videos to avoid too many transcript requests.
    normal_videos = normal_videos[:10]

    print(f"Using {len(normal_videos)} normal videos for BERTopic test.")

    if not normal_videos:
        print("No normal videos found.")
        return

    print("Fetching transcripts for selected videos...")
    normal_videos = add_transcripts_to_videos(normal_videos, sleep_seconds=5.0)

    transcript_count = sum(
        1 for video in normal_videos
        if video.get("has_transcript")
    )

    print(f"Videos with transcripts: {transcript_count}/{len(normal_videos)}")

    print("Classifying videos with baseline classifier...")
    normal_videos = predict_video_categories(normal_videos)

    print("Running BERTopic...")
    normal_videos, topic_info = run_bertopic_on_videos(normal_videos)

    print("\nBERTopic topic info:")
    print(format_topic_info(topic_info))

    print("\nVideos with BERTopic themes:")
    for video in normal_videos:
        print("=" * 80)
        print("Title:", video["title"])
        print("Category:", video.get("predicted_category"))
        print("Has transcript:", video.get("has_transcript"))
        print("Duration seconds:", video.get("duration_seconds"))
        print("Is short:", video.get("is_short"))
        print("BERTopic topic ID:", video.get("bertopic_topic_id"))
        print("BERTopic theme:", video.get("bertopic_theme"))
        print("URL:", video["url"])


if __name__ == "__main__":
    main()