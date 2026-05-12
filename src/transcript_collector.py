from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

import time


def get_video_transcript(video_id: str, languages: list[str] | None = None) -> str | None:
    if languages is None:
        languages = ["en"]

    try:
        ytt_api = YouTubeTranscriptApi()
        transcript = ytt_api.fetch(video_id, languages=languages)

        transcript_text = " ".join(
            item.text.replace("\n", " ")
            for item in transcript
        )

        return transcript_text.strip()

    except (TranscriptsDisabled, NoTranscriptFound, VideoUnavailable):
        return None

    except Exception as e:
        print(f"Could not fetch transcript for video {video_id}: {e}")
        return None


def add_transcripts_to_videos(
    videos: list[dict],
    sleep_seconds: float = 5.0
) -> list[dict]:
    videos_with_transcripts = []

    for index, video in enumerate(videos):
        video_id = video["video_id"]

        print(f"Fetching transcript {index + 1}/{len(videos)}: {video.get('title', video_id)}")

        transcript = get_video_transcript(video_id)

        video_copy = video.copy()
        video_copy["transcript"] = transcript
        video_copy["has_transcript"] = transcript is not None

        if transcript is None:
            video_copy["transcript_error"] = "No transcript available or transcript request failed."
        else:
            video_copy["transcript_error"] = None

        videos_with_transcripts.append(video_copy)

        # Sleep between requests, but not after the last one.
        if index < len(videos) - 1 and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    return videos_with_transcripts