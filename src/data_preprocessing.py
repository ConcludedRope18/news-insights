from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# CATEGORY_MAPPING = {
#     "POLITICS": "POLITICS",

#     "WORLD NEWS": "WORLD",
#     "WORLDPOST": "WORLD",
#     "THE WORLDPOST": "WORLD",
#     "U.S. NEWS": "WORLD",

#     "BUSINESS": "BUSINESS",
#     "MONEY": "BUSINESS",

#     "ENTERTAINMENT": "ENTERTAINMENT",
#     "COMEDY": "ENTERTAINMENT",
#     "MEDIA": "ENTERTAINMENT",

#     "SPORTS": "SPORTS",

#     "TECH": "TECH_SCIENCE",
#     "SCIENCE": "TECH_SCIENCE",

#     "WELLNESS": "HEALTH",
#     "HEALTHY LIVING": "HEALTH",

#     "CRIME": "CRIME",

#     "STYLE": "LIFESTYLE",
#     "STYLE & BEAUTY": "LIFESTYLE",
#     "HOME & LIVING": "LIFESTYLE",
#     "FOOD & DRINK": "LIFESTYLE",
#     "TASTE": "LIFESTYLE",
#     "TRAVEL": "LIFESTYLE",
#     "PARENTING": "LIFESTYLE",
#     "PARENTS": "LIFESTYLE",
#     "WEDDINGS": "LIFESTYLE",
#     "DIVORCE": "LIFESTYLE",
#     "FIFTY": "LIFESTYLE",

#     "ARTS": "ARTS_CULTURE",
#     "ARTS & CULTURE": "ARTS_CULTURE",
#     "CULTURE & ARTS": "ARTS_CULTURE",

#     "GREEN": "ENVIRONMENT",
#     "ENVIRONMENT": "ENVIRONMENT",

#     "EDUCATION": "EDUCATION",
#     "COLLEGE": "EDUCATION",

#     "RELIGION": "RELIGION",

#     "BLACK VOICES": "SOCIAL_ISSUES",
#     "QUEER VOICES": "SOCIAL_ISSUES",
#     "LATINO VOICES": "SOCIAL_ISSUES",
#     "WOMEN": "SOCIAL_ISSUES",
#     "IMPACT": "SOCIAL_ISSUES",

#     "GOOD NEWS": "OTHER",
#     "WEIRD NEWS": "OTHER",
# }

CATEGORY_MAPPING = {
    # Politics and international affairs are merged because many TV news stories
    # combine domestic politics, diplomacy, conflict, and world events.
    "POLITICS": "POLITICS_WORLD",
    "WORLD NEWS": "POLITICS_WORLD",
    "WORLDPOST": "POLITICS_WORLD",
    "THE WORLDPOST": "POLITICS_WORLD",
    "U.S. NEWS": "POLITICS_WORLD",

    # Economy, markets, companies, money.
    "BUSINESS": "BUSINESS",
    "MONEY": "BUSINESS",

    # Health and wellness.
    "WELLNESS": "HEALTH",
    "HEALTHY LIVING": "HEALTH",

    # Entertainment, media, arts, culture, celebrities.
    "ENTERTAINMENT": "ENTERTAINMENT_CULTURE",
    "COMEDY": "ENTERTAINMENT_CULTURE",
    "MEDIA": "ENTERTAINMENT_CULTURE",
    "ARTS": "ENTERTAINMENT_CULTURE",
    "ARTS & CULTURE": "ENTERTAINMENT_CULTURE",
    "CULTURE & ARTS": "ENTERTAINMENT_CULTURE",

    # Sports remains separate because it is usually easy to identify.
    "SPORTS": "SPORTS",

    # Science, technology, climate, environment.
    "TECH": "SCIENCE_TECH_ENVIRONMENT",
    "SCIENCE": "SCIENCE_TECH_ENVIRONMENT",
    "GREEN": "SCIENCE_TECH_ENVIRONMENT",
    "ENVIRONMENT": "SCIENCE_TECH_ENVIRONMENT",

    # Crime/legal incidents.
    "CRIME": "CRIME",

    # Lifestyle, travel, food, home, relationships, parenting.
    "STYLE": "LIFESTYLE",
    "STYLE & BEAUTY": "LIFESTYLE",
    "HOME & LIVING": "LIFESTYLE",
    "FOOD & DRINK": "LIFESTYLE",
    "TASTE": "LIFESTYLE",
    "TRAVEL": "LIFESTYLE",
    "PARENTING": "LIFESTYLE",
    "PARENTS": "LIFESTYLE",
    "WEDDINGS": "LIFESTYLE",
    "DIVORCE": "LIFESTYLE",
    "FIFTY": "LIFESTYLE",

    # Social identity, inequality, activism, social impact.
    "BLACK VOICES": "SOCIAL_ISSUES",
    "QUEER VOICES": "SOCIAL_ISSUES",
    "LATINO VOICES": "SOCIAL_ISSUES",
    "WOMEN": "SOCIAL_ISSUES",
    "IMPACT": "SOCIAL_ISSUES",

    # Small or ambiguous categories.
    "EDUCATION": "OTHER",
    "COLLEGE": "OTHER",
    "RELIGION": "OTHER",
    "GOOD NEWS": "OTHER",
    "WEIRD NEWS": "OTHER",
}

def load_huffpost_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_json(path, lines=True)
    return df


def prepare_huffpost_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required_columns = ["headline", "short_description", "category"]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df_model = df[required_columns].copy()

    df_model["headline"] = df_model["headline"].fillna("")
    df_model["short_description"] = df_model["short_description"].fillna("")

    df_model["text"] = (
        df_model["headline"].astype(str)
        + " "
        + df_model["short_description"].astype(str)
    )

    df_model["text"] = df_model["text"].str.strip()
    df_model = df_model[df_model["text"] != ""]

    df_model = df_model.rename(columns={"category": "label"})

    df_model["label"] = df_model["label"].map(CATEGORY_MAPPING)
    df_model = df_model.dropna(subset=["label"]) # Remove rows not included in mapping

    return df_model[["text", "label"]]


def split_dataset(
    df_model: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42
):
    X = df_model["text"]
    y = df_model["label"]

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )