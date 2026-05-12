from pathlib import Path
from datetime import datetime, timezone, timedelta
import os
import re
import isodate

from dotenv import load_dotenv
from googleapiclient.discovery import build


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"

load_dotenv(ENV_PATH)

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")


def get_youtube_client():
    if not YOUTUBE_API_KEY:
        raise ValueError("YOUTUBE_API_KEY not found. Check your .env file.")

    return build("youtube", "v3", developerKey=YOUTUBE_API_KEY)


def extract_channel_identifier(channel_url: str) -> tuple[str, str]:
    channel_url = channel_url.strip()

    # Handle format: https://www.youtube.com/@BBCNews
    handle_match = re.search(r"youtube\.com/@([^/?]+)", channel_url)
    if handle_match:
        return "handle", handle_match.group(1)

    # Channel ID format: https://www.youtube.com/channel/UCxxxx
    channel_id_match = re.search(r"youtube\.com/channel/([^/?]+)", channel_url)
    if channel_id_match:
        return "channel_id", channel_id_match.group(1)

    # Custom URL format: https://www.youtube.com/c/BBCNews
    custom_match = re.search(r"youtube\.com/c/([^/?]+)", channel_url)
    if custom_match:
        return "custom", custom_match.group(1)

    # Fallback: assume the user pasted a raw channel ID
    if channel_url.startswith("UC"):
        return "channel_id", channel_url

    raise ValueError("Could not extract channel identifier from URL.")


def resolve_channel_id(youtube, channel_url: str) -> str:
    identifier_type, identifier = extract_channel_identifier(channel_url)

    if identifier_type == "channel_id":
        return identifier

    if identifier_type == "handle":
        # YouTube API supports forHandle for handles.
        request = youtube.channels().list(
            part="id",
            forHandle=identifier
        )
        response = request.execute()

        items = response.get("items", [])
        if not items:
            raise ValueError(f"No channel found for handle: {identifier}")

        return items[0]["id"]

    if identifier_type == "custom":
        # Custom /c/ URLs are less direct. Search is a practical fallback.
        request = youtube.search().list(
            part="snippet",
            q=identifier,
            type="channel",
            maxResults=1
        )
        response = request.execute()

        items = response.get("items", [])
        if not items:
            raise ValueError(f"No channel found for custom name: {identifier}")

        return items[0]["snippet"]["channelId"]

    raise ValueError("Unsupported channel identifier type.")


def get_uploads_playlist_id(youtube, channel_id: str) -> str:
    request = youtube.channels().list(
        part="contentDetails",
        id=channel_id
    )
    response = request.execute()

    items = response.get("items", [])
    if not items:
        raise ValueError(f"No channel found with ID: {channel_id}")

    uploads_playlist_id = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
    return uploads_playlist_id

def fetch_video_details(youtube, video_ids: list[str]) -> dict:
    if not video_ids:
        return {}

    details = {}

    # YouTube videos.list allows up to 50 IDs per request
    for i in range(0, len(video_ids), 50):
        batch_ids = video_ids[i:i + 50]

        request = youtube.videos().list(
            part="snippet,contentDetails",
            id=",".join(batch_ids)
        )
        response = request.execute()

        for item in response.get("items", []):
            video_id = item["id"]
            snippet = item["snippet"]
            content_details = item.get("contentDetails", {})

            duration_iso = content_details.get("duration", "PT0S")
            duration_seconds = int(isodate.parse_duration(duration_iso).total_seconds())

            details[video_id] = {
                "video_id": video_id,
                "title": snippet.get("title", ""),
                "description": snippet.get("description", ""),
                "published_at": snippet.get("publishedAt", ""),
                "duration_seconds": duration_seconds,
                "is_short": duration_seconds <= 90,
                "url": f"https://www.youtube.com/watch?v={video_id}"
            }

    return details


def fetch_videos_from_uploads_playlist(
    youtube,
    uploads_playlist_id: str,
    days_back: int = 7,
    max_videos: int = 50
) -> list[dict]:
    cutoff_date = datetime.now(timezone.utc) - timedelta(days=days_back)

    video_ids = []
    next_page_token = None

    while len(video_ids) < max_videos:
        request = youtube.playlistItems().list(
            part="snippet",
            playlistId=uploads_playlist_id,
            maxResults=50,
            pageToken=next_page_token
        )
        response = request.execute()

        for item in response.get("items", []):
            snippet = item["snippet"]

            published_at_str = snippet["publishedAt"]
            published_at = datetime.fromisoformat(
                published_at_str.replace("Z", "+00:00")
            )

            if published_at < cutoff_date:
                video_details = fetch_video_details(youtube, video_ids)
                return list(video_details.values())

            video_id = snippet["resourceId"]["videoId"]
            video_ids.append(video_id)

            if len(video_ids) >= max_videos:
                break

        next_page_token = response.get("nextPageToken")

        if not next_page_token:
            break

    video_details = fetch_video_details(youtube, video_ids)
    return list(video_details.values())


def fetch_recent_channel_videos(
    channel_url: str,
    days_back: int = 7,
    max_videos: int = 50
) -> list[dict]:
    youtube = get_youtube_client()

    channel_id = resolve_channel_id(youtube, channel_url)
    uploads_playlist_id = get_uploads_playlist_id(youtube, channel_id)

    videos = fetch_videos_from_uploads_playlist(
        youtube=youtube,
        uploads_playlist_id=uploads_playlist_id,
        days_back=days_back,
        max_videos=max_videos
    )

    return videos


if __name__ == "__main__":
    from transcript_collector import add_transcripts_to_videos
    from classifier_service import predict_video_categories

    test_channel_url = "https://www.youtube.com/@BBCNews"

    videos = fetch_recent_channel_videos(
        channel_url=test_channel_url,
        days_back=7,
        max_videos=5
    )

    videos = add_transcripts_to_videos(videos)
    videos = predict_video_categories(videos)

    print(f"Found {len(videos)} videos.")

    for video in videos:
        print("=" * 80)
        print(video["published_at"])
        print(video["title"])
        print(video["url"])
        print("Has transcript:", video["has_transcript"])
        print("Predicted category:", video["predicted_category"])
        print("Confidence:", round(video["category_confidence"], 3))

        if video["transcript"]:
            print("Transcript preview:", video["transcript"][:300])
        else:
            print("No transcript available.")