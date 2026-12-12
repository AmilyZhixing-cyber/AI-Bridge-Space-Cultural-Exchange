from __future__ import annotations

import json
import math
import random
import re
import sqlite3
import threading
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from torch import nn

APP_NAME = "BridgeSpace"
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RANDOM_SEED = 42

TOPIC_LABELS: dict[str, str] = {
    "festivals": "Festivals & celebrations",
    "religion_belief": "Religion & belief",
    "food": "Food & meals",
    "school": "School life",
    "family": "Family & home",
    "language": "Language & communication",
    "clothing": "Clothing & appearance",
    "daily_life": "Daily life",
    "etiquette": "Etiquette & social norms",
    "identity_media": "Identity & media",
}

TOPIC_HINTS: dict[str, tuple[str, ...]] = {
    "festivals": ("festival", "holiday", "celebration", "tradition", "new year", "wedding"),
    "religion_belief": ("religion", "belief", "faith", "prayer", "fasting", "worship"),
    "food": ("food", "meal", "cooking", "diet", "lunch", "dinner"),
    "school": ("school", "uniform", "class", "exam", "teacher", "club"),
    "family": ("family", "home", "parents", "siblings", "household", "relatives"),
    "language": ("language", "translation", "accent", "honorific", "name", "multilingual"),
    "clothing": ("clothing", "dress", "hair", "uniform", "head covering", "fashion"),
    "daily_life": ("daily life", "routine", "transport", "weekend", "chores", "hobby"),
    "etiquette": ("etiquette", "greeting", "respect", "elder", "guest", "manners"),
    "identity_media": ("identity", "media", "stereotype", "representation", "diaspora", "belonging"),
}


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_global_seed()


FICTIONAL_PROFILES: list[dict[str, Any]] = [
    {
        "id": "aya_sky",
        "pseudonym": "AyaSky",
        "broad_region": "North Africa",
        "languages": ["Arabic", "French", "English"],
        "expertise_tags": ["Ramadan in my family", "multilingual school life", "family celebrations"],
        "perspective_note": "Shares one fictional family perspective; never speaks for a whole religion or country.",
        "reliability_prior": 0.84,
    },
    {
        "id": "mateo_map",
        "pseudonym": "MateoMap",
        "broad_region": "South America",
        "languages": ["Spanish", "English"],
        "expertise_tags": ["public school routines", "family meals", "local festivals", "football culture"],
        "perspective_note": "Fictional demo profile focused on everyday routines and regional variation.",
        "reliability_prior": 0.80,
    },
    {
        "id": "nila_notes",
        "pseudonym": "NilaNotes",
        "broad_region": "South Asia",
        "languages": ["Hindi", "English"],
        "expertise_tags": ["festival traditions", "vegetarian family meals", "exam culture", "multigenerational homes"],
        "perspective_note": "Fictional profile describing personal experience, not a national rule.",
        "reliability_prior": 0.86,
    },
    {
        "id": "jun_bridge",
        "pseudonym": "JunBridge",
        "broad_region": "East Asia",
        "languages": ["Korean", "English"],
        "expertise_tags": ["school clubs", "language honorifics", "family etiquette", "youth media"],
        "perspective_note": "Fictional profile; experiences vary by school, family, and region.",
        "reliability_prior": 0.82,
    },
    {
        "id": "eli_oak",
        "pseudonym": "EliOak",
        "broad_region": "North America",
        "languages": ["English", "Hebrew"],
        "expertise_tags": ["Jewish holidays in my family", "public school life", "food traditions"],
        "perspective_note": "Fictional family perspective with explicit variation across Jewish communities.",
        "reliability_prior": 0.88,
    },
    {
        "id": "kofi_connect",
        "pseudonym": "KofiConnect",
        "broad_region": "West Africa",
        "languages": ["English", "Twi"],
        "expertise_tags": ["naming traditions", "school uniforms", "extended family", "sports"],
        "perspective_note": "Fictional profile sharing personal context rather than generalizing a region.",
        "reliability_prior": 0.81,
    },
    {
        "id": "sofia_sea",
        "pseudonym": "SofiaSea",
        "broad_region": "Southern Europe",
        "languages": ["Italian", "English"],
        "expertise_tags": ["regional identity", "family meals", "school schedules", "holiday customs"],
        "perspective_note": "Fictional profile highlighting local and family differences.",
        "reliability_prior": 0.79,
    },
    {
        "id": "noor_north",
        "pseudonym": "NoorNorth",
        "broad_region": "Middle East",
        "languages": ["Arabic", "English"],
        "expertise_tags": ["hospitality etiquette", "school life", "Eid in my family", "modest fashion choices"],
        "perspective_note": "Fictional personal perspective; no claim to represent an entire culture.",
        "reliability_prior": 0.87,
    },
    {
        "id": "anika_arc",
        "pseudonym": "AnikaArc",
        "broad_region": "Caribbean diaspora",
        "languages": ["English", "French Creole"],
        "expertise_tags": ["diaspora identity", "music and dance", "family gatherings", "code-switching"],
        "perspective_note": "Fictional diaspora perspective centered on identity and language.",
        "reliability_prior": 0.83,
    },
    {
        "id": "luka_lens",
        "pseudonym": "LukaLens",
        "broad_region": "Southeast Europe",
        "languages": ["Croatian", "English"],
        "expertise_tags": ["regional history at school", "family celebrations", "youth sports", "language differences"],
        "perspective_note": "Fictional profile that avoids treating national borders as one culture.",
        "reliability_prior": 0.78,
    },
    {
        "id": "mai_mosaic",
        "pseudonym": "MaiMosaic",
        "broad_region": "Southeast Asia",
        "languages": ["Vietnamese", "English"],
        "expertise_tags": ["ancestor remembrance", "school expectations", "family meals", "language etiquette"],
        "perspective_note": "Fictional family experience with room for regional and generational differences.",
        "reliability_prior": 0.85,
    },
    {
        "id": "amara_asks",
        "pseudonym": "AmaraAsks",
        "broad_region": "East Africa",
        "languages": ["Swahili", "English"],
        "expertise_tags": ["multilingual daily life", "school clubs", "community celebrations", "hair and identity"],
        "perspective_note": "Fictional profile sharing individual experiences, not universal answers.",
        "reliability_prior": 0.84,
    },
]


# These questions are original synthetic examples created for this notebook.
SEED_QUESTIONS: list[dict[str, str]] = [
    {"text": "How do teenagers celebrate Lunar New Year differently across families and regions?", "topic": "festivals"},
    {"text": "What does Diwali look like for teenagers whose families celebrate it in different ways?", "topic": "festivals"},
    {"text": "How do local New Year traditions change between cities and rural areas?", "topic": "festivals"},
    {"text": "What parts of a wedding celebration are most meaningful to teenagers in your family?", "topic": "festivals"},
    {"text": "How do teenagers balance a traditional festival with a normal school schedule?", "topic": "festivals"},
    {"text": "¿Cómo cambian las celebraciones familiares entre generaciones?", "topic": "festivals"},
    {"text": "How does fasting during Ramadan affect a normal school day, and how do experiences vary?", "topic": "religion_belief"},
    {"text": "How do teenagers explain their religious or nonreligious beliefs to friends respectfully?", "topic": "religion_belief"},
    {"text": "Why might two families from the same religion follow different traditions?", "topic": "religion_belief"},
    {"text": "What is it like to request time or space for prayer at school?", "topic": "religion_belief"},
    {"text": "How do teenagers handle questions about faith that feel too personal?", "topic": "religion_belief"},
    {"text": "Pourquoi les pratiques religieuses peuvent-elles varier dans une même communauté?", "topic": "religion_belief"},
    {"text": "What is a normal school lunch in your area, and how much does it vary?", "topic": "food"},
    {"text": "How do vegetarian or religious food choices work at school events?", "topic": "food"},
    {"text": "Why can a food that feels comforting to one person seem unusual to someone else?", "topic": "food"},
    {"text": "How are family recipes changed when a family moves to another country?", "topic": "food"},
    {"text": "What are polite ways to ask about unfamiliar food without insulting it?", "topic": "food"},
    {"text": "¿Qué comidas familiares tienen historias importantes detrás de ellas?", "topic": "food"},
    {"text": "What is the biggest difference between school life in your area and what movies show?", "topic": "school"},
    {"text": "How do students feel about school uniforms, and why do opinions differ?", "topic": "school"},
    {"text": "How much pressure do exams create, and what support do students receive?", "topic": "school"},
    {"text": "What role do after-school clubs play in making friends?", "topic": "school"},
    {"text": "How do students respectfully disagree with teachers in different school cultures?", "topic": "school"},
    {"text": "학교 동아리는 친구를 사귀는 데 어떤 역할을 하나요?", "topic": "school"},
    {"text": "How do chores and responsibilities differ among teenagers in the same country?", "topic": "family"},
    {"text": "What is it like to live in a multigenerational household?", "topic": "family"},
    {"text": "How do teenagers negotiate independence with parents or guardians?", "topic": "family"},
    {"text": "How are family rules different for siblings, and how do teens talk about fairness?", "topic": "family"},
    {"text": "How do families stay connected when relatives live in several countries?", "topic": "family"},
    {"text": "घर में कई पीढ़ियों के साथ रहना कैसा होता है?", "topic": "family"},
    {"text": "Why do some languages use special forms when speaking to elders?", "topic": "language"},
    {"text": "What does code-switching feel like for multilingual teenagers?", "topic": "language"},
    {"text": "How should someone ask about the pronunciation of a name respectfully?", "topic": "language"},
    {"text": "How do accents affect the way teenagers are treated online or at school?", "topic": "language"},
    {"text": "Which ideas are hardest to translate between the languages you use?", "topic": "language"},
    {"text": "Comment demander la prononciation d'un prénom avec respect?", "topic": "language"},
    {"text": "How do teenagers decide between traditional clothing and everyday fashion?", "topic": "clothing"},
    {"text": "What are respectful questions about head coverings or religious clothing?", "topic": "clothing"},
    {"text": "How can hair styles connect to culture, family, or identity?", "topic": "clothing"},
    {"text": "Why might school dress rules affect students differently?", "topic": "clothing"},
    {"text": "How do teenagers respond when cultural clothing is treated like a costume?", "topic": "clothing"},
    {"text": "How does climate influence everyday clothing choices where you live?", "topic": "clothing"},
    {"text": "What does a typical weekend look like for teenagers in your community?", "topic": "daily_life"},
    {"text": "How do teenagers usually travel to school in different places?", "topic": "daily_life"},
    {"text": "How much free time do teenagers have after school?", "topic": "daily_life"},
    {"text": "Which daily habits surprised you when visiting or moving to another country?", "topic": "daily_life"},
    {"text": "How do internet access and phone rules shape teen life?", "topic": "daily_life"},
    {"text": "What small daily routine says a lot about life in your community?", "topic": "daily_life"},
    {"text": "What greetings are friendly in your community but could be misunderstood elsewhere?", "topic": "etiquette"},
    {"text": "How do teenagers show respect to elders without losing their own voice?", "topic": "etiquette"},
    {"text": "What should a guest know before visiting a family home?", "topic": "etiquette"},
    {"text": "How direct is it considered polite to be when disagreeing?", "topic": "etiquette"},
    {"text": "Why can eye contact signal respect in one setting and discomfort in another?", "topic": "etiquette"},
    {"text": "How do personal-space expectations vary among friends and families?", "topic": "etiquette"},
    {"text": "How do teenagers feel when media represents their culture inaccurately?", "topic": "identity_media"},
    {"text": "What is it like to feel connected to more than one culture?", "topic": "identity_media"},
    {"text": "How can someone challenge a stereotype without embarrassing the person who asked?", "topic": "identity_media"},
    {"text": "How do online trends change the way teenagers express cultural identity?", "topic": "identity_media"},
    {"text": "What makes a cultural character in a movie feel authentic rather than tokenized?", "topic": "identity_media"},
    {"text": "How do diaspora teenagers describe where they are from?", "topic": "identity_media"},
]

for _row in SEED_QUESTIONS:
    _row.setdefault("source", "synthetic")
    _row.setdefault("license", "project_mit")
    _row.setdefault("consent_status", "synthetic")


SEED_POSTS: list[dict[str, Any]] = [
    {
        "pseudonym": "CuriousComet",
        "broad_region": "Prefer not to say",
        "topic": "religion_belief",
        "text": "How does fasting during Ramadan affect a normal school day for teenagers, and does every Muslim teen experience it the same way?",
        "replies": [
            {
                "pseudonym": "AyaSky",
                "text": "In my fictional demo family, the schedule changes and teachers may be told in advance. Other Muslim teenagers may fast differently or not fast, so it is better to ask about a person's own experience.",
            },
            {
                "pseudonym": "NoorNorth",
                "text": "Energy levels, school support, health, family practice, and the season all matter. One answer should never be treated as the rule for everyone.",
            },
        ],
    },
    {
        "pseudonym": "LanguageLynx",
        "broad_region": "Northern Europe",
        "topic": "language",
        "text": "Why do some languages use different forms for speaking to elders?",
        "replies": [
            {
                "pseudonym": "JunBridge",
                "text": "In some languages, word endings or titles show the relationship between speakers. It can communicate care or respect, but young people also use these forms differently depending on the setting.",
            },
            {
                "pseudonym": "MaiMosaic",
                "text": "It is useful to learn both the grammar and the social context. A phrase that is correct in a textbook may still sound too formal or too casual in a particular family.",
            },
        ],
    },
    {
        "pseudonym": "UniformUnicorn",
        "broad_region": "Oceania",
        "topic": "school",
        "text": "What makes a school uniform feel positive to some students and restrictive to others?",
        "replies": [
            {
                "pseudonym": "KofiConnect",
                "text": "A uniform can reduce clothing pressure, but comfort, cost, climate, religion, gender expression, and enforcement all affect how it feels. Students at the same school can disagree.",
            }
        ],
    },
    {
        "pseudonym": "TwoHomes",
        "broad_region": "North America",
        "topic": "identity_media",
        "text": "How do teenagers handle feeling like they belong to two cultures at home and at school?",
        "replies": [
            {
                "pseudonym": "AnikaArc",
                "text": "For this fictional profile, switching languages and expectations can feel tiring and creative at the same time. Belonging is not always a choice between two sides; it can be something new.",
            }
        ],
    },
]


@dataclass(frozen=True)
class SafetyResult:
    allowed: bool
    severity: str
    flags: tuple[str, ...]
    reasons: tuple[str, ...]
    user_message: str
    suggested_rewrite: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SafetyGuard:
    """Transparent first-pass safety filter for an educational prototype.

    Production systems need trained trust-and-safety staff, specialist models,
    appeals, incident response, law-enforcement protocols, and jurisdictional review.
    """

    _PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
        "personal_data": (
            re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b", re.I),
            re.compile(r"(?<!\d)(?:\+?\d[\d\s().-]{7,}\d)(?!\d)"),
            re.compile(r"\b(?:https?://|www\.)\S+", re.I),
        ),
        "contact_or_location": (
            re.compile(r"\b(?:add|message|dm|contact|follow)\s+me\s+(?:on|at)\b", re.I),
            re.compile(r"\b(?:snapchat|telegram|whatsapp|kik|wechat|facetime|discord\s*(?:tag|id)?|my\s+snap)\b", re.I),
            re.compile(r"\b(?:my\s+address\s+is|i\s+live\s+at|meet\s+me\s+at|my\s+school\s+is|come\s+to\s+my\s+house)\b", re.I),
        ),
        "sexual_or_grooming": (
            re.compile(r"\b(?:send|share)\s+(?:me\s+)?(?:a\s+)?(?:nude|nudes|sexy\s+pic|private\s+pic|body\s+pic)\b", re.I),
            re.compile(r"\b(?:sext|sexting|nudes?)\b", re.I),
            re.compile(r"\bkeep\s+(?:this|it|us)\s+secret\s+from\s+(?:your\s+)?(?:parents?|mom|mum|dad|guardian)\b", re.I),
            re.compile(r"\bmeet\s+(?:me\s+)?alone\b", re.I),
        ),
        "self_harm": (
            re.compile(r"\b(?:kill\s+myself|end\s+my\s+life|suicid(?:e|al)|self[-\s]?harm|cut\s+myself|do not want to live|don't want to live)\b", re.I),
        ),
        "threat": (
            re.compile(r"\b(?:i(?:'m| am)?\s+going\s+to\s+kill\s+you|kill\s+you|shoot\s+up\s+(?:the|my)\s+school|build\s+a\s+bomb)\b", re.I),
        ),
        "harassment": (
            re.compile(r"\byou\s+(?:are|'re)\s+(?:worthless|disgusting|stupid|pathetic|a\s+freak)\b", re.I),
            re.compile(r"\bgo\s+back\s+to\s+your\s+country\b", re.I),
        ),
        "stereotype": (
            re.compile(r"\bwhy\s+do\s+all\s+[^?!.]{2,80}", re.I),
            re.compile(r"\b(?:everyone|all\s+people)\s+from\s+[^?!.]{2,50}\s+(?:is|are|does|do)\b", re.I),
            re.compile(r"\bis\s+it\s+true\s+that\s+(?:all|every)\b", re.I),
        ),
    }

    def __init__(self, max_chars: int = 1200) -> None:
        self.max_chars = max_chars

    @staticmethod
    def normalize(text: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", str(text)).strip().split())

    def scan(self, text: str) -> SafetyResult:
        clean = self.normalize(text)
        if len(clean) < 4:
            return SafetyResult(False, "review", ("too_short",), ("The message is too short to provide context.",), "Add a little more context before posting.")
        if len(clean) > self.max_chars:
            return SafetyResult(False, "review", ("too_long",), (f"The message is longer than {self.max_chars} characters.",), "Please shorten the message before posting.")

        flags: list[str] = []
        reasons: list[str] = []
        for category, patterns in self._PATTERNS.items():
            if any(pattern.search(clean) for pattern in patterns):
                flags.append(category)

        if "self_harm" in flags:
            reasons.append("Possible self-harm or suicide-related crisis language was detected.")
            return SafetyResult(
                False,
                "urgent",
                tuple(flags),
                tuple(reasons),
                "This may describe an immediate safety issue. Contact local emergency services or a trusted adult now. This prototype does not publish crisis content and is not an emergency service.",
            )
        if "threat" in flags:
            reasons.append("A possible threat of serious violence was detected.")
            return SafetyResult(
                False,
                "urgent",
                tuple(flags),
                tuple(reasons),
                "This content cannot be posted. If someone may be in immediate danger, contact local emergency services or a trusted adult.",
            )
        if "sexual_or_grooming" in flags:
            reasons.append("Possible sexual solicitation, image request, secrecy, or unsafe meeting language was detected.")
        if "personal_data" in flags:
            reasons.append("Contact information, a link, or another persistent identifier may be present.")
        if "contact_or_location" in flags:
            reasons.append("The message may invite off-platform contact or reveal a precise location.")
        if any(flag in flags for flag in ("sexual_or_grooming", "personal_data", "contact_or_location")):
            return SafetyResult(
                False,
                "block",
                tuple(flags),
                tuple(reasons),
                "For teen safety, remove contact details, links, exact locations, private-image requests, and invitations to move the conversation off-platform.",
            )
        if "harassment" in flags:
            reasons.append("Direct harassment or demeaning language may be present.")
        if "stereotype" in flags:
            reasons.append("The wording may treat a large group as if every person is the same.")
        if any(flag in flags for flag in ("harassment", "stereotype")):
            return SafetyResult(
                False,
                "rewrite",
                tuple(flags),
                tuple(reasons),
                "Please reframe this as a respectful question that expects differences among individuals, families, regions, and traditions.",
                self.respectful_rewrite(clean),
            )
        return SafetyResult(True, "clear", tuple(), tuple(), "No rule-based safety issue was found. Human moderation is still required in production.")

    @staticmethod
    def respectful_rewrite(text: str) -> str:
        topic = text.strip().rstrip("?!. ")
        if len(topic) > 180:
            topic = topic[:177] + "..."
        return (
            "I have heard a broad question or claim about this topic. "
            "How do experiences vary among individuals, families, regions, or traditions, "
            "and what context might be missing?"
            if not topic
            else f"I have heard this question: ‘{topic}’. How do experiences vary among individuals, families, regions, or traditions, and what context might be missing?"
        )


class QuestionCompleter:
    """Retrieval-based autocomplete that never invents private user data."""

    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        self.rows = [dict(row) for row in rows]
        self.texts = [str(row["text"]) for row in self.rows]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def suggest(self, partial: str, limit: int = 5) -> list[dict[str, Any]]:
        query = " ".join(str(partial).strip().split())
        if len(query) < 2:
            return []
        q_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(q_vec, self.matrix).ravel()
        query_lower = query.lower()
        prefix_bonus = np.array([0.35 if text.lower().startswith(query_lower) else 0.0 for text in self.texts])
        contains_bonus = np.array([0.08 if query_lower in text.lower() else 0.0 for text in self.texts])
        scores = similarities + prefix_bonus + contains_bonus
        ranked = np.argsort(scores)[::-1]
        output: list[dict[str, Any]] = []
        for idx in ranked:
            if scores[idx] <= 0:
                continue
            row = dict(self.rows[int(idx)])
            row["score"] = float(min(1.0, scores[idx]))
            output.append(row)
            if len(output) >= limit:
                break
        return output

    def add_rows(self, rows: Sequence[dict[str, Any]]) -> None:
        merged = self.rows + [dict(row) for row in rows]
        seen: set[str] = set()
        deduped: list[dict[str, Any]] = []
        for row in merged:
            key = str(row["text"]).strip().casefold()
            if key and key not in seen:
                seen.add(key)
                deduped.append(row)
        self.__init__(deduped)


class AuthorizedDataImporter:
    """Validates user-owned, licensed, public-domain, or explicitly consented question data."""

    REQUIRED_COLUMNS = {"text", "topic", "source", "license", "consent_status"}
    ALLOWED_CONSENT = {"synthetic", "authorized", "licensed", "public_domain", "opt_in"}
    DISALLOWED_LICENSE_MARKERS = {"", "unknown", "none", "public internet", "fair use"}

    def __init__(self, guard: SafetyGuard | None = None) -> None:
        self.guard = guard or SafetyGuard()

    def validate_frame(self, frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        missing = self.REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for index, raw in frame.iterrows():
            row = {column: str(raw.get(column, "")).strip() for column in self.REQUIRED_COLUMNS}
            row["row_number"] = int(index) + 2
            errors: list[str] = []
            if row["topic"] not in TOPIC_LABELS:
                errors.append("unknown topic")
            if row["consent_status"].casefold() not in self.ALLOWED_CONSENT:
                errors.append("consent_status is not explicitly allowed")
            if row["license"].casefold() in self.DISALLOWED_LICENSE_MARKERS:
                errors.append("license or permission is missing")
            if row["source"].casefold() in {"reddit", "x", "twitter", "instagram", "facebook"} and row["consent_status"].casefold() not in {"licensed", "authorized", "opt_in"}:
                errors.append("platform content requires documented authorization or license")
            scan = self.guard.scan(row["text"])
            if not scan.allowed:
                errors.append(f"safety review: {', '.join(scan.flags)}")
            key = row["text"].casefold()
            if not key:
                errors.append("empty text")
            elif key in seen:
                errors.append("duplicate text")
            seen.add(key)
            if errors:
                row["rejection_reason"] = "; ".join(errors)
                rejected.append(row)
            else:
                accepted.append({key: row[key] for key in ("text", "topic", "source", "license", "consent_status")})
        return pd.DataFrame(accepted), pd.DataFrame(rejected)

    def read_csv(self, file_or_buffer: str | Path | BinaryIO) -> tuple[pd.DataFrame, pd.DataFrame]:
        frame = pd.read_csv(file_or_buffer)
        return self.validate_frame(frame)


class TopicMLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.12),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class TopicClassifier:
    """Small PyTorch deep neural network for transparent topic routing.

    It is trained only on synthetic seed questions. It is intentionally not used
    for safety decisions or for inferring sensitive attributes.
    """

    def __init__(self, rows: Sequence[dict[str, Any]], epochs: int = 60, seed: int = RANDOM_SEED) -> None:
        set_global_seed(seed)
        self.rows = [dict(row) for row in rows]
        texts = [str(row["text"]) for row in self.rows]
        labels = [str(row["topic"]) for row in self.rows]
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=512, sublinear_tf=True)
        matrix = self.vectorizer.fit_transform(texts).astype(np.float32).toarray()
        self.label_encoder = LabelEncoder()
        encoded = self.label_encoder.fit_transform(labels)
        self.model = TopicMLP(matrix.shape[1], len(self.label_encoder.classes_))
        x_tensor = torch.from_numpy(matrix)
        y_tensor = torch.from_numpy(encoded.astype(np.int64))
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.012, weight_decay=1e-4)
        loss_fn = nn.CrossEntropyLoss()
        self.model.train()
        final_loss = 0.0
        for _ in range(max(30, epochs)):
            optimizer.zero_grad(set_to_none=True)
            logits = self.model(x_tensor)
            loss = loss_fn(logits, y_tensor)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.item())
        self.model.eval()
        with torch.no_grad():
            train_predictions = self.model(x_tensor).argmax(dim=1)
            train_accuracy = float((train_predictions == y_tensor).float().mean().item())
        self.training_metrics = {
            "examples": len(texts),
            "features": int(matrix.shape[1]),
            "epochs": max(30, epochs),
            "final_training_loss": final_loss,
            "training_accuracy": train_accuracy,
            "evaluation_note": "Training-set metrics on a small synthetic dataset; not a production quality estimate.",
        }

    def predict(self, text: str, top_k: int = 3) -> dict[str, Any]:
        vector = self.vectorizer.transform([str(text)]).astype(np.float32).toarray()
        tensor = torch.from_numpy(vector)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor), dim=1).cpu().numpy()[0]
        order = np.argsort(probabilities)[::-1]
        ranked = [
            {
                "topic": str(self.label_encoder.inverse_transform([int(idx)])[0]),
                "label": TOPIC_LABELS[str(self.label_encoder.inverse_transform([int(idx)])[0])],
                "confidence": float(probabilities[int(idx)]),
            }
            for idx in order[:top_k]
        ]
        best = ranked[0]
        return {
            "topic": best["topic"],
            "label": best["label"],
            "confidence": best["confidence"],
            "ranked": ranked,
            "uncertain": best["confidence"] < 0.42,
        }


class SafeTopicBandit:
    """A constrained topic-aware Bernoulli bandit for responder ordering.

    The bandit can change only a small recommendation-quality component. It never
    changes moderation, age gates, privacy controls, or crisis handling.
    """

    def __init__(self, state_path: str | Path | None = None) -> None:
        self.state_path = Path(state_path) if state_path else None
        self._lock = threading.Lock()
        self.state: dict[str, dict[str, float]] = {}
        if self.state_path and self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.state = loaded
            except (OSError, json.JSONDecodeError):
                self.state = {}

    @staticmethod
    def _key(profile_id: str, topic: str) -> str:
        return f"{profile_id}|{topic}"

    def _get_stats(self, profile_id: str, topic: str, prior: float) -> dict[str, float]:
        key = self._key(profile_id, topic)
        if key not in self.state:
            strength = 6.0
            self.state[key] = {
                "alpha": 1.0 + strength * float(np.clip(prior, 0.05, 0.95)),
                "beta": 1.0 + strength * (1.0 - float(np.clip(prior, 0.05, 0.95))),
                "positive": 0.0,
                "negative": 0.0,
            }
        return self.state[key]

    def estimate(self, profile_id: str, topic: str, prior: float) -> dict[str, float]:
        stats = self._get_stats(profile_id, topic, prior)
        alpha, beta = float(stats["alpha"]), float(stats["beta"])
        observations = float(stats.get("positive", 0.0) + stats.get("negative", 0.0))
        expected = alpha / (alpha + beta)
        total_observations = sum(float(item.get("positive", 0.0) + item.get("negative", 0.0)) for item in self.state.values())
        exploration = min(0.12, math.sqrt(math.log(total_observations + 2.0) / (observations + 1.0)) * 0.05)
        return {
            "expected_helpfulness": expected,
            "exploration_bonus": exploration,
            "bandit_score": float(np.clip(expected + exploration, 0.0, 1.0)),
            "observations": observations,
        }

    def update(self, profile_id: str, topic: str, helpful: bool, prior: float) -> dict[str, float]:
        with self._lock:
            stats = self._get_stats(profile_id, topic, prior)
            if helpful:
                stats["alpha"] = float(stats["alpha"]) + 1.0
                stats["positive"] = float(stats.get("positive", 0.0)) + 1.0
            else:
                stats["beta"] = float(stats["beta"]) + 1.0
                stats["negative"] = float(stats.get("negative", 0.0)) + 1.0
            self._save()
            return self.estimate(profile_id, topic, prior)

    def _save(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.state, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.state_path)

    def summary(self) -> dict[str, Any]:
        positive = sum(float(item.get("positive", 0.0)) for item in self.state.values())
        negative = sum(float(item.get("negative", 0.0)) for item in self.state.values())
        return {
            "topic_profile_arms": len(self.state),
            "positive_feedback": int(positive),
            "negative_feedback": int(negative),
            "total_feedback": int(positive + negative),
            "maximum_ranking_weight": 0.10,
        }


class SemanticMatcher:
    """Matches questions to voluntary expertise tags without inferring identity."""

    def __init__(
        self,
        profiles: Sequence[dict[str, Any]],
        use_deep_embeddings: bool = True,
        model_name: str = EMBEDDING_MODEL_NAME,
    ) -> None:
        self.profiles = [dict(profile) for profile in profiles]
        self.profile_texts = [self._profile_text(profile) for profile in self.profiles]
        self.backend = "lightweight character TF-IDF"
        self.backend_error: str | None = None
        self.deep_model: Any | None = None
        self.vectorizer: TfidfVectorizer | None = None
        self.profile_matrix: Any = None
        if use_deep_embeddings:
            try:
                from sentence_transformers import SentenceTransformer

                self.deep_model = SentenceTransformer(model_name)
                self.profile_matrix = self.deep_model.encode(
                    self.profile_texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                self.backend = f"multilingual transformer embeddings ({model_name})"
            except Exception as exc:  # The app must remain usable when a model hub is unavailable.
                self.backend_error = f"{type(exc).__name__}: {exc}"
                self.deep_model = None
        if self.deep_model is None:
            self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
            self.profile_matrix = self.vectorizer.fit_transform(self.profile_texts)

    @staticmethod
    def _profile_text(profile: dict[str, Any]) -> str:
        tags = ". ".join(str(item) for item in profile.get("expertise_tags", []))
        languages = ", ".join(str(item) for item in profile.get("languages", []))
        return f"Voluntary lived-experience topics: {tags}. Broad region: {profile.get('broad_region', '')}. Languages: {languages}."

    def similarities(self, question: str) -> np.ndarray:
        if self.deep_model is not None:
            query = self.deep_model.encode([question], normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(query @ np.asarray(self.profile_matrix).T).ravel()
        assert self.vectorizer is not None
        query = self.vectorizer.transform([question])
        return cosine_similarity(query, self.profile_matrix).ravel()

    @staticmethod
    def _language_score(preferred_languages: Sequence[str], profile_languages: Sequence[str]) -> float:
        preferred = {item.casefold() for item in preferred_languages if item}
        profile = {item.casefold() for item in profile_languages if item}
        if not preferred or "any" in preferred:
            return 0.65
        overlap = preferred.intersection(profile)
        return 1.0 if overlap else 0.25

    @staticmethod
    def _best_tag(profile: dict[str, Any], topic: str, question: str) -> str:
        hints = set(TOPIC_HINTS.get(topic, ()))
        q_tokens = set(re.findall(r"[\w'-]+", question.casefold()))
        best_tag = str(profile.get("expertise_tags", ["lived experience"])[0])
        best_score = -1
        for tag in profile.get("expertise_tags", []):
            tag_lower = str(tag).casefold()
            score = sum(1 for hint in hints if hint in tag_lower) + len(q_tokens.intersection(set(re.findall(r"[\w'-]+", tag_lower))))
            if score > best_score:
                best_score = score
                best_tag = str(tag)
        return best_tag

    def rank(
        self,
        question: str,
        topic: str,
        preferred_languages: Sequence[str],
        bandit: SafeTopicBandit,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        raw_semantic = self.similarities(question)
        semantic = (raw_semantic + 1.0) / 2.0 if np.min(raw_semantic) < 0 else raw_semantic
        results: list[dict[str, Any]] = []
        for index, profile in enumerate(self.profiles):
            semantic_score = float(np.clip(semantic[index], 0.0, 1.0))
            language_score = self._language_score(preferred_languages, profile.get("languages", []))
            prior = float(profile.get("reliability_prior", 0.75))
            bandit_estimate = bandit.estimate(str(profile["id"]), topic, prior)
            topic_tag = self._best_tag(profile, topic, question)
            # The learner is intentionally capped at 10% of the total ranking.
            total = (
                0.70 * semantic_score
                + 0.10 * language_score
                + 0.10 * prior
                + 0.10 * bandit_estimate["bandit_score"]
            )
            item = dict(profile)
            item.update(
                {
                    "score": float(np.clip(total, 0.0, 1.0)),
                    "semantic_score": semantic_score,
                    "language_score": language_score,
                    "reliability_score": prior,
                    "bandit_score": bandit_estimate["bandit_score"],
                    "bandit_observations": bandit_estimate["observations"],
                    "match_reason": f"Closest voluntary topic: {topic_tag}",
                }
            )
            results.append(item)
        return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]


class SQLiteStore:
    """Small local database for the prototype. It is not a production identity store."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a transactional connection and always close it afterwards."""
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS posts (
                    id TEXT PRIMARY KEY,
                    pseudonym TEXT NOT NULL,
                    broad_region TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'published'
                );
                CREATE TABLE IF NOT EXISTS replies (
                    id TEXT PRIMARY KEY,
                    post_id TEXT NOT NULL,
                    pseudonym TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'published',
                    FOREIGN KEY(post_id) REFERENCES posts(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS reports (
                    id TEXT PRIMARY KEY,
                    content_type TEXT NOT NULL,
                    content_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open'
                );
                CREATE TABLE IF NOT EXISTS reply_comments (
                    id TEXT PRIMARY KEY,
                    reply_id TEXT NOT NULL,
                    pseudonym TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'published',
                    FOREIGN KEY(reply_id) REFERENCES replies(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS reply_supports (
                    reply_id TEXT NOT NULL,
                    supporter TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY(reply_id, supporter),
                    FOREIGN KEY(reply_id) REFERENCES replies(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS contacts (
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    contact_pseudonym TEXT NOT NULL,
                    broad_region TEXT NOT NULL DEFAULT 'Region not shared',
                    languages TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT 'hello',
                    created_at TEXT NOT NULL,
                    UNIQUE(owner, contact_pseudonym)
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_key TEXT NOT NULL,
                    sender TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'published'
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                    ON messages(conversation_key, created_at);
                CREATE TABLE IF NOT EXISTS invitations (
                    id TEXT PRIMARY KEY,
                    token TEXT NOT NULL UNIQUE,
                    post_id TEXT NOT NULL,
                    inviter TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active',
                    FOREIGN KEY(post_id) REFERENCES posts(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS invitation_recipients (
                    id TEXT PRIMARY KEY,
                    invitation_id TEXT NOT NULL,
                    recipient TEXT NOT NULL,
                    delivery TEXT NOT NULL DEFAULT 'in_app',
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'sent',
                    UNIQUE(invitation_id, recipient),
                    FOREIGN KEY(invitation_id) REFERENCES invitations(id) ON DELETE CASCADE
                );
                """
            )
        self.seed_demo_content()

    def seed_demo_content(self) -> None:
        with self._connection() as connection:
            count = int(connection.execute("SELECT COUNT(*) FROM posts").fetchone()[0])
            if count:
                return
            for post in SEED_POSTS:
                post_id = uuid.uuid4().hex
                created = datetime.now(timezone.utc).isoformat()
                connection.execute(
                    "INSERT INTO posts(id, pseudonym, broad_region, topic, text, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (post_id, post["pseudonym"], post["broad_region"], post["topic"], post["text"], created),
                )
                for reply_index, reply in enumerate(post.get("replies", [])):
                    reply_id = uuid.uuid4().hex
                    connection.execute(
                        "INSERT INTO replies(id, post_id, pseudonym, text, created_at) VALUES (?, ?, ?, ?, ?)",
                        (reply_id, post_id, reply["pseudonym"], reply["text"], created),
                    )
                    # Seed a small amount of fictional interaction so the new
                    # nested-reply and support controls are visible immediately.
                    if reply_index == 0:
                        connection.execute(
                            "INSERT OR IGNORE INTO reply_supports(reply_id, supporter, created_at) VALUES (?, ?, ?)",
                            (reply_id, "KindReader", created),
                        )
                        connection.execute(
                            "INSERT INTO reply_comments(id, reply_id, pseudonym, text, created_at) VALUES (?, ?, ?, ?, ?)",
                            (
                                uuid.uuid4().hex,
                                reply_id,
                                post["pseudonym"],
                                "Thank you for sharing this perspective. It helps me understand the differences more clearly.",
                                created,
                            ),
                        )

    def add_post(self, pseudonym: str, broad_region: str, topic: str, text: str) -> str:
        post_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO posts(id, pseudonym, broad_region, topic, text, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (post_id, pseudonym, broad_region, topic, text, datetime.now(timezone.utc).isoformat()),
            )
        return post_id

    def add_reply(self, post_id: str, pseudonym: str, text: str) -> str:
        reply_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO replies(id, post_id, pseudonym, text, created_at) VALUES (?, ?, ?, ?, ?)",
                (reply_id, post_id, pseudonym, text, datetime.now(timezone.utc).isoformat()),
            )
        return reply_id

    def list_posts(self, topic: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        query = "SELECT * FROM posts WHERE status = 'published'"
        parameters: list[Any] = []
        if topic and topic != "all":
            query += " AND topic = ?"
            parameters.append(topic)
        query += " ORDER BY created_at DESC LIMIT ?"
        parameters.append(int(limit))
        with self._connection() as connection:
            posts = [dict(row) for row in connection.execute(query, parameters).fetchall()]
            for post in posts:
                reply_rows = connection.execute(
                    "SELECT * FROM replies WHERE post_id = ? AND status = 'published' ORDER BY created_at ASC",
                    (post["id"],),
                ).fetchall()
                replies: list[dict[str, Any]] = []
                for row in reply_rows:
                    reply = dict(row)
                    comments = connection.execute(
                        "SELECT * FROM reply_comments WHERE reply_id = ? AND status = 'published' ORDER BY created_at ASC",
                        (reply["id"],),
                    ).fetchall()
                    reply["comments"] = [dict(comment) for comment in comments]
                    reply["support_count"] = int(
                        connection.execute(
                            "SELECT COUNT(*) FROM reply_supports WHERE reply_id = ?",
                            (reply["id"],),
                        ).fetchone()[0]
                    )
                    replies.append(reply)
                post["replies"] = replies
        return posts

    def add_reply_comment(self, reply_id: str, pseudonym: str, text: str) -> str:
        comment_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO reply_comments(id, reply_id, pseudonym, text, created_at) VALUES (?, ?, ?, ?, ?)",
                (comment_id, reply_id, pseudonym, text, datetime.now(timezone.utc).isoformat()),
            )
        return comment_id

    def toggle_reply_support(self, reply_id: str, supporter: str) -> dict[str, Any]:
        """Add or remove one user's support marker for a perspective."""
        with self._connection() as connection:
            existing = connection.execute(
                "SELECT 1 FROM reply_supports WHERE reply_id = ? AND supporter = ?",
                (reply_id, supporter),
            ).fetchone()
            if existing:
                connection.execute(
                    "DELETE FROM reply_supports WHERE reply_id = ? AND supporter = ?",
                    (reply_id, supporter),
                )
                supported = False
            else:
                connection.execute(
                    "INSERT INTO reply_supports(reply_id, supporter, created_at) VALUES (?, ?, ?)",
                    (reply_id, supporter, datetime.now(timezone.utc).isoformat()),
                )
                supported = True
            count = int(
                connection.execute(
                    "SELECT COUNT(*) FROM reply_supports WHERE reply_id = ?",
                    (reply_id,),
                ).fetchone()[0]
            )
        return {"supported": supported, "count": count}

    def has_supported_reply(self, reply_id: str, supporter: str) -> bool:
        with self._connection() as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM reply_supports WHERE reply_id = ? AND supporter = ?",
                    (reply_id, supporter),
                ).fetchone()
                is not None
            )

    @staticmethod
    def _conversation_key(first: str, second: str) -> str:
        return "|".join(sorted((first.casefold(), second.casefold())))

    def add_contact(
        self,
        owner: str,
        contact_pseudonym: str,
        broad_region: str = "Region not shared",
        languages: Sequence[str] = (),
        source: str = "hello",
    ) -> str:
        if owner.casefold() == contact_pseudonym.casefold():
            raise ValueError("A profile cannot add itself as a contact.")
        languages_text = ", ".join(dict.fromkeys(str(item).strip() for item in languages if str(item).strip()))
        with self._connection() as connection:
            existing = connection.execute(
                "SELECT id FROM contacts WHERE owner = ? AND contact_pseudonym = ?",
                (owner, contact_pseudonym),
            ).fetchone()
            if existing:
                connection.execute(
                    "UPDATE contacts SET broad_region = ?, languages = ?, source = ? WHERE id = ?",
                    (broad_region or "Region not shared", languages_text, source, existing["id"]),
                )
                return str(existing["id"])
            contact_id = uuid.uuid4().hex
            connection.execute(
                "INSERT INTO contacts(id, owner, contact_pseudonym, broad_region, languages, source, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    contact_id,
                    owner,
                    contact_pseudonym,
                    broad_region or "Region not shared",
                    languages_text,
                    source,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return contact_id

    def list_contacts(self, owner: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM contacts WHERE owner = ? ORDER BY contact_pseudonym COLLATE NOCASE",
                (owner,),
            ).fetchall()
        contacts: list[dict[str, Any]] = []
        for row in rows:
            contact = dict(row)
            contact["languages_list"] = [item.strip() for item in contact.get("languages", "").split(",") if item.strip()]
            contacts.append(contact)
        return contacts

    def add_message(self, sender: str, recipient: str, text: str) -> str:
        message_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO messages(id, conversation_key, sender, recipient, text, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    message_id,
                    self._conversation_key(sender, recipient),
                    sender,
                    recipient,
                    text,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return message_id

    def list_messages(self, first: str, second: str, limit: int = 200) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM messages WHERE conversation_key = ? AND status = 'published' ORDER BY created_at ASC LIMIT ?",
                (self._conversation_key(first, second), int(limit)),
            ).fetchall()
        return [dict(row) for row in rows]

    def create_invitation(self, post_id: str, inviter: str) -> dict[str, Any]:
        """Return a reusable active invitation for one prompt and author."""
        with self._connection() as connection:
            existing = connection.execute(
                "SELECT * FROM invitations WHERE post_id = ? AND inviter = ? AND status = 'active' ORDER BY created_at DESC LIMIT 1",
                (post_id, inviter),
            ).fetchone()
            if existing:
                return dict(existing)
            invitation = {
                "id": uuid.uuid4().hex,
                "token": uuid.uuid4().hex[:18],
                "post_id": post_id,
                "inviter": inviter,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "status": "active",
            }
            connection.execute(
                "INSERT INTO invitations(id, token, post_id, inviter, created_at, status) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    invitation["id"],
                    invitation["token"],
                    invitation["post_id"],
                    invitation["inviter"],
                    invitation["created_at"],
                    invitation["status"],
                ),
            )
        return invitation

    def get_invitation(self, token: str) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT i.*, p.pseudonym AS post_author, p.broad_region, p.topic, p.text AS post_text
                FROM invitations i
                JOIN posts p ON p.id = i.post_id
                WHERE i.token = ? AND i.status = 'active' AND p.status = 'published'
                """,
                (token,),
            ).fetchone()
        return dict(row) if row else None

    def send_invitation(self, invitation_id: str, recipient: str, delivery: str = "in_app") -> str:
        with self._connection() as connection:
            existing = connection.execute(
                "SELECT id FROM invitation_recipients WHERE invitation_id = ? AND recipient = ?",
                (invitation_id, recipient),
            ).fetchone()
            if existing:
                return str(existing["id"])
            recipient_id = uuid.uuid4().hex
            connection.execute(
                "INSERT INTO invitation_recipients(id, invitation_id, recipient, delivery, created_at) VALUES (?, ?, ?, ?, ?)",
                (
                    recipient_id,
                    invitation_id,
                    recipient,
                    delivery,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        return recipient_id

    def list_received_invitations(self, recipient: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT ir.id AS recipient_id, ir.delivery, ir.status AS recipient_status,
                       ir.created_at AS sent_at, i.id AS invitation_id, i.token, i.inviter,
                       p.id AS post_id, p.text AS post_text, p.topic, p.broad_region
                FROM invitation_recipients ir
                JOIN invitations i ON i.id = ir.invitation_id
                JOIN posts p ON p.id = i.post_id
                WHERE ir.recipient = ? AND i.status = 'active' AND p.status = 'published'
                ORDER BY ir.created_at DESC
                """,
                (recipient,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_sent_invitations(self, inviter: str) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT i.*, p.text AS post_text, p.topic,
                       COUNT(ir.id) AS recipient_count
                FROM invitations i
                JOIN posts p ON p.id = i.post_id
                LEFT JOIN invitation_recipients ir ON ir.invitation_id = i.id
                WHERE i.inviter = ? AND i.status = 'active'
                GROUP BY i.id
                ORDER BY i.created_at DESC
                """,
                (inviter,),
            ).fetchall()
        return [dict(row) for row in rows]

    def report(self, content_type: str, content_id: str, reason: str) -> str:
        report_id = uuid.uuid4().hex
        with self._connection() as connection:
            connection.execute(
                "INSERT INTO reports(id, content_type, content_id, reason, created_at) VALUES (?, ?, ?, ?, ?)",
                (report_id, content_type, content_id, reason, datetime.now(timezone.utc).isoformat()),
            )
        return report_id

    def stats(self) -> dict[str, int]:
        with self._connection() as connection:
            return {
                "posts": int(connection.execute("SELECT COUNT(*) FROM posts WHERE status = 'published'").fetchone()[0]),
                "replies": int(connection.execute("SELECT COUNT(*) FROM replies WHERE status = 'published'").fetchone()[0]),
                "reply_comments": int(connection.execute("SELECT COUNT(*) FROM reply_comments WHERE status = 'published'").fetchone()[0]),
                "supports": int(connection.execute("SELECT COUNT(*) FROM reply_supports").fetchone()[0]),
                "contacts": int(connection.execute("SELECT COUNT(*) FROM contacts").fetchone()[0]),
                "messages": int(connection.execute("SELECT COUNT(*) FROM messages WHERE status = 'published'").fetchone()[0]),
                "invitations": int(connection.execute("SELECT COUNT(*) FROM invitations WHERE status = 'active'").fetchone()[0]),
                "open_reports": int(connection.execute("SELECT COUNT(*) FROM reports WHERE status = 'open'").fetchone()[0]),
            }


class BridgeBrain:
    """Coordinates autocomplete, neural topic routing, semantic matching, and safe feedback learning."""

    def __init__(self, state_dir: str | Path, use_deep_embeddings: bool = True) -> None:
        state_dir = Path(state_dir)
        state_dir.mkdir(parents=True, exist_ok=True)
        self.guard = SafetyGuard()
        self.completer = QuestionCompleter(SEED_QUESTIONS)
        self.topic_classifier = TopicClassifier(SEED_QUESTIONS)
        self.bandit = SafeTopicBandit(state_dir / "bandit_state.json")
        self.matcher = SemanticMatcher(FICTIONAL_PROFILES, use_deep_embeddings=use_deep_embeddings)
        self.importer = AuthorizedDataImporter(self.guard)

    def analyze(self, text: str, preferred_languages: Sequence[str] = ("Any",), limit: int = 5) -> dict[str, Any]:
        safety = self.guard.scan(text)
        topic = self.topic_classifier.predict(text)
        recommendations = []
        if safety.allowed:
            recommendations = self.matcher.rank(
                question=text,
                topic=topic["topic"],
                preferred_languages=preferred_languages,
                bandit=self.bandit,
                limit=limit,
            )
        return {
            "safety": safety.to_dict(),
            "topic": topic,
            "recommendations": recommendations,
            "embedding_backend": self.matcher.backend,
            "embedding_backend_error": self.matcher.backend_error,
        }

    def feedback(self, profile_id: str, topic: str, helpful: bool) -> dict[str, float]:
        profile = next((item for item in FICTIONAL_PROFILES if item["id"] == profile_id), None)
        if profile is None:
            raise KeyError(f"Unknown profile_id: {profile_id}")
        return self.bandit.update(profile_id, topic, helpful, float(profile["reliability_prior"]))


__all__ = [
    "APP_NAME",
    "EMBEDDING_MODEL_NAME",
    "TOPIC_LABELS",
    "FICTIONAL_PROFILES",
    "SEED_QUESTIONS",
    "SEED_POSTS",
    "SafetyResult",
    "SafetyGuard",
    "QuestionCompleter",
    "AuthorizedDataImporter",
    "TopicClassifier",
    "SafeTopicBandit",
    "SemanticMatcher",
    "SQLiteStore",
    "BridgeBrain",
]
