from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_PATH))

from sentiment_service import predict_video_sentiments


videos = [
    {
        "title": "Markets rise after positive inflation report",
        "description": "Investors reacted positively to new economic data.",
        "analysis_text": "Markets rise after positive inflation report Investors reacted positively to new economic data."
    },
    {
        "title": "Two killed after car crashes into crowd",
        "description": "Police are investigating after several people were injured.",
        "analysis_text": "Two killed after car crashes into crowd Police are investigating after several people were injured."
    }
]

videos = predict_video_sentiments(videos)

for video in videos:
    print("=" * 80)
    print(video["title"])
    print(video["sentiment_label"], round(video["sentiment_score"], 3))