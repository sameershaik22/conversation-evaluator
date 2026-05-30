"""
config.py — Central configuration for the Conversation Evaluation System.
All tuneable constants live here. Override via environment variables.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Root paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
INDEXES_DIR = BASE_DIR / "indexes"
OUTPUTS_DIR = BASE_DIR / "outputs"
CONVERSATIONS_DIR = BASE_DIR / "conversations"
DOCS_DIR = BASE_DIR / "docs"
API_DIR = BASE_DIR / "api"

# ---------------------------------------------------------------------------
# Data files
# ---------------------------------------------------------------------------
RAW_CSV = DATA_DIR / "Facets Assignment.csv"
ENRICHED_CSV = DATA_DIR / "enriched_facets.csv"
BENCHMARK_CSV = OUTPUTS_DIR / "benchmark_results.csv"
SAMPLE_CONVERSATIONS = CONVERSATIONS_DIR / "sample_50_conversations.json"

# ---------------------------------------------------------------------------
# Embeddings / index
# ---------------------------------------------------------------------------
EMBEDDINGS_FILE = EMBEDDINGS_DIR / "facet_embeddings.npy"
METADATA_FILE = EMBEDDINGS_DIR / "facet_metadata.pkl"
INDEX_FILE = INDEXES_DIR / "faiss_facets.index"
INDEX_META_FILE = INDEXES_DIR / "faiss_facets_meta.pkl"

# ---------------------------------------------------------------------------
# Models (override via env vars)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL: str = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
LLM_MODEL: str = os.getenv("LLM_MODEL", "Qwen/Qwen2-7B-Instruct")
LLM_FALLBACK_MODEL: str = os.getenv("LLM_FALLBACK_MODEL", "Qwen/Qwen2-1.5B-Instruct")

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "15"))
DEFAULT_SCORE_THRESHOLD: float = float(os.getenv("DEFAULT_SCORE_THRESHOLD", "0.15"))
MAX_FACETS_PER_LLM_CALL: int = int(os.getenv("MAX_FACETS_PER_LLM_CALL", "20"))
EMBEDDING_BATCH_SIZE: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "64"))

# ---------------------------------------------------------------------------
# Confidence weighting (Task 8)
# ---------------------------------------------------------------------------
LLM_CONFIDENCE_WEIGHT: float = float(os.getenv("LLM_CONFIDENCE_WEIGHT", "0.7"))
RETRIEVAL_CONFIDENCE_WEIGHT: float = float(
    os.getenv("RETRIEVAL_CONFIDENCE_WEIGHT", "0.3")
)

# ---------------------------------------------------------------------------
# LLM generation
# ---------------------------------------------------------------------------
LLM_MAX_NEW_TOKENS: int = int(os.getenv("LLM_MAX_NEW_TOKENS", "512"))
LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
LLM_DO_SAMPLE: bool = os.getenv("LLM_DO_SAMPLE", "false").lower() == "true"

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------
API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
API_PORT: int = int(os.getenv("API_PORT", "8000"))
API_WORKERS: int = int(os.getenv("API_WORKERS", "1"))
API_TITLE: str = "Conversation Evaluation API"
API_VERSION: str = "1.0.0"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT: str = "%(asctime)s [%(levelname)s] %(name)s - %(message)s"

# ---------------------------------------------------------------------------
# Taxonomy — canonical category + subcategory map (Task 1)
# ---------------------------------------------------------------------------
CATEGORY_TAXONOMY: dict[str, dict[str, str]] = {
    # ── Personality ───────────────────────────────────────────────────── #
    "Personality": {
        "subcategories": [
            "Core Traits", "Big Five", "Decision Behavior",
            "Social Orientation", "Emotional Disposition",
        ],
        "keywords": [
            "personalit", "trait", "temperament", "disposition",
            "risktaking", "naivety", "openness", "conscientiousness",
            "neuroticism", "agreeableness", "extraversion", "introversion",
            "impulsiv", "conservative", "liberal", "individu",
        ],
    },
    # ── Leadership ────────────────────────────────────────────────────── #
    "Leadership": {
        "subcategories": [
            "Leadership Style", "Team Management", "Vision & Strategy",
            "Delegation", "Influence",
        ],
        "keywords": [
            "leader", "manag", "delegat", "supervis", "execut",
            "authorit", "empower", "coach", "mentor", "transactional",
            "transform", "democratic", "autocrat", "servant leader",
            "laissez", "charismat",
        ],
    },
    # ── Communication ─────────────────────────────────────────────────── #
    "Communication": {
        "subcategories": [
            "Verbal Communication", "Non-Verbal Communication",
            "Written Communication", "Active Listening", "Public Speaking",
        ],
        "keywords": [
            "communicat", "articul", "speak", "listen", "verbal",
            "non-verbal", "written", "express", "storytell", "outspok",
            "talkat", "brevit", "sentence", "language", "comprehen",
            "auditory", "eye-contact",
        ],
    },
    # ── Emotion ───────────────────────────────────────────────────────── #
    "Emotion": {
        "subcategories": [
            "Positive Affect", "Negative Affect", "Mood Regulation",
            "Emotional Expression", "Emotional Stability",
        ],
        "keywords": [
            "emotion", "mood", "affect", "feeling", "sentiment",
            "happin", "sadness", "anger", "anxiet", "fear", "joy",
            "bliss", "merri", "morose", "discontentm", "optimis",
            "pessimis", "hysteria", "depress", "irritab", "neuroticism",
        ],
    },
    # ── Empathy ───────────────────────────────────────────────────────── #
    "Empathy": {
        "subcategories": [
            "Cognitive Empathy", "Affective Empathy",
            "Compassion", "Perspective Taking", "Empathic Concern",
        ],
        "keywords": [
            "empathy", "compassion", "caring", "warmth", "kind",
            "perspective", "understand", "sensitiv", "affection",
            "compassion fatigue", "big-heart", "warmheart",
        ],
    },
    # ── Reasoning ─────────────────────────────────────────────────────── #
    "Reasoning": {
        "subcategories": [
            "Logical Reasoning", "Statistical Reasoning", "Numerical Reasoning",
            "Spatial Reasoning", "Analogical Reasoning",
        ],
        "keywords": [
            "reasoning", "logic", "analyt", "numeric", "statistic",
            "spatial", "analogi", "sequenc", "calculat", "math",
            "estimat", "synthesis", "critical", "deduct", "induct",
        ],
    },
    # ── Safety ────────────────────────────────────────────────────────── #
    "Safety": {
        "subcategories": [
            "Physical Safety", "Emotional Safety", "Psychological Safety",
            "Safety Compliance", "Risk Awareness",
        ],
        "keywords": [
            "safety", "harm", "danger", "protect", "compli",
            "risk aware", "precaution", "secure", "violence",
            "physical-violence", "safe", "harmful",
        ],
    },
    # ── Decision Making ───────────────────────────────────────────────── #
    "Decision Making": {
        "subcategories": [
            "Decision Speed", "Decision Confidence", "Risk Assessment",
            "Judgment Under Uncertainty", "Consequence Evaluation",
        ],
        "keywords": [
            "decis", "judgment", "judging", "consequen", "choice",
            "resolut", "deliberat", "decisiv", "indecis",
            "decision-making", "time orient",
        ],
    },
    # ── Conflict Resolution ───────────────────────────────────────────── #
    "Conflict Resolution": {
        "subcategories": [
            "Mediation", "Negotiation", "Compromise",
            "Confrontation Style", "Peace-Making",
        ],
        "keywords": [
            "conflict", "mediat", "negotiat", "comprom", "reconcil",
            "disagree", "confrontat", "peac", "resolv", "equitable",
            "cantankerous", "hostil", "disrespect",
        ],
    },
    # ── Behavioral Traits ─────────────────────────────────────────────── #
    "Behavioral Traits": {
        "subcategories": [
            "Habit Formation", "Impulse Control", "Routine & Structure",
            "Compulsive Behavior", "Avoidance",
        ],
        "keywords": [
            "behavior", "habit", "routine", "compulsiv", "impuls",
            "avoidin", "slothful", "disciplin", "orderly", "casual",
            "organizat", "structured", "selfcontrol", "withdrawl",
        ],
    },
    # ── Social Skills ─────────────────────────────────────────────────── #
    "Social Skills": {
        "subcategories": [
            "Networking", "Collaboration", "Social Boldness",
            "Relationship Building", "Cultural Sensitivity",
        ],
        "keywords": [
            "social", "interpersonal", "relation", "collaborat",
            "teamwork", "network", "affili", "civic", "community",
            "social bold", "peer", "participat", "cooperat", "civility",
        ],
    },
    # ── Professional Skills ───────────────────────────────────────────── #
    "Professional Skills": {
        "subcategories": [
            "Technical Skills", "Time Management", "Meeting Deadlines",
            "Data & Analytics", "Problem Solving",
        ],
        "keywords": [
            "profes", "career", "work", "job", "skill", "training",
            "deadline", "data analys", "troubleshoot", "computer",
            "technical", "specialist", "meeting", "feedback", "delegat",
        ],
    },
    # ── Cognitive Traits ──────────────────────────────────────────────── #
    "Cognitive Traits": {
        "subcategories": [
            "Memory", "Attention", "Processing Speed",
            "Creativity", "Intelligence",
        ],
        "keywords": [
            "cognit", "intellect", "memory", "attent", "process",
            "creative", "iq", "intelligence", "innovat", "rapid",
            "working memory", "inattentiv", "divided attent",
        ],
    },
    # ── Psychological & Wellbeing ─────────────────────────────────────── #
    "Psychological": {
        "subcategories": [
            "Self-Concept", "Mental Health", "Resilience",
            "Mindfulness", "Burnout",
        ],
        "keywords": [
            "psycholog", "self-", "selfd", "selfe", "esteem",
            "efficacy", "resilience", "mindful", "burnout", "depress",
            "burnout", "wellbeing", "identity", "ego",
        ],
    },
    # ── Spiritual & Values ────────────────────────────────────────────── #
    "Spiritual": {
        "subcategories": [
            "Religious Practice", "Spiritual Virtue",
            "Meditative Practice", "Sacred Texts", "Philosophical Alignment",
        ],
        "keywords": [
            "spiritual", "religious", "meditat", "prayer", "sacred",
            "divine", "sufi", "buddhist", "hindu", "islamic", "jewish",
            "sikh", "quran", "kabbalah", "yoga", "bhagavad",
        ],
    },
    # ── Health & Biology ──────────────────────────────────────────────── #
    "Health & Biology": {
        "subcategories": [
            "Physical Health", "Mental Health Indicators",
            "Biological Markers", "Sleep & Recovery", "Nutrition",
        ],
        "keywords": [
            "health", "sleep", "diet", "exercise", "nutrition",
            "medical", "hormone", "genetic", "metabolic", "immune",
            "caffein", "polygenic", "chromatin", "basophil", "parathyroid",
        ],
    },
    # ── Ethical & Moral ───────────────────────────────────────────────── #
    "Ethical": {
        "subcategories": [
            "Honesty & Integrity", "Fairness", "Accountability",
            "Ethical Standards", "Moral Reasoning",
        ],
        "keywords": [
            "ethic", "moral", "integrity", "honest", "justice",
            "fair", "accountab", "dishonet", "righteou", "dignit",
            "exemplar", "decen", "holiness", "satya",
        ],
    },
    # ── Motivational ─────────────────────────────────────────────────── #
    "Motivational": {
        "subcategories": [
            "Intrinsic Motivation", "Achievement Drive", "Goal Setting",
            "Perseverance", "Ambition",
        ],
        "keywords": [
            "motivat", "ambition", "goal", "achiev", "drive",
            "persever", "hardwork", "determinat", "intrinsic",
            "significan", "purpose", "ardenc", "doggedness",
        ],
    },
}

# Ordered list for fallback matching (most specific first)
ORDERED_CATEGORIES = list(CATEGORY_TAXONOMY.keys())

# ---------------------------------------------------------------------------
# Subcategory inference rules — maps (category, keyword-fragments) → subcategory
# ---------------------------------------------------------------------------
SUBCATEGORY_RULES: list[tuple[str, list[str], str]] = [
    # Leadership
    ("Leadership", ["democratic", "transactional", "transform", "servant", "autocrat", "laissez", "charismat"], "Leadership Style"),
    ("Leadership", ["delegat", "empower", "coach", "mentor"], "Delegation"),
    ("Leadership", ["vision", "strateg", "goal", "direct"], "Vision & Strategy"),
    ("Leadership", ["team", "manag", "supervis"], "Team Management"),
    # Communication
    ("Communication", ["non-verbal", "eye-contact", "gesture", "body language"], "Non-Verbal Communication"),
    ("Communication", ["listen", "auditory", "comprehen"], "Active Listening"),
    ("Communication", ["speak", "present", "public", "verbal"], "Verbal Communication"),
    ("Communication", ["written", "sentence", "spelling", "brevit"], "Written Communication"),
    # Emotion
    ("Emotion", ["happin", "joy", "bliss", "merri", "optimis", "content"], "Positive Affect"),
    ("Emotion", ["sad", "morose", "depress", "pessimis", "discontentm", "desperat"], "Negative Affect"),
    ("Emotion", ["irritab", "anger", "hostil", "hysteria", "neurotic"], "Mood Regulation"),
    # Empathy
    ("Empathy", ["cognitive empathy", "perspective", "mentaliz"], "Cognitive Empathy"),
    ("Empathy", ["compassion fatigue"], "Compassion"),
    ("Empathy", ["warmth", "warmheart", "big-heart", "affection", "kind"], "Affective Empathy"),
    # Reasoning
    ("Reasoning", ["statistic", "numeric", "calculat", "math", "estimat"], "Numerical Reasoning"),
    ("Reasoning", ["spatial", "visual", "pattern"], "Spatial Reasoning"),
    ("Reasoning", ["analogi", "sequenc"], "Analogical Reasoning"),
    ("Reasoning", ["logic", "deduct", "induct", "critical"], "Logical Reasoning"),
    # Decision Making
    ("Decision Making", ["speed", "rapid", "quick"], "Decision Speed"),
    ("Decision Making", ["confidence", "confid", "resolut", "decisiv"], "Decision Confidence"),
    ("Decision Making", ["consequen", "judging", "evaluat"], "Consequence Evaluation"),
    # Conflict Resolution
    ("Conflict Resolution", ["mediat", "negotiat"], "Mediation"),
    ("Conflict Resolution", ["comprom", "balance", "equitable"], "Compromise"),
    ("Conflict Resolution", ["confrontat", "disagree", "cantankerous", "hostil"], "Confrontation Style"),
    # Personality
    ("Personality", ["risktaking", "adventure", "boldness", "daring", "brazen"], "Decision Behavior"),
    ("Personality", ["extraversion", "outgoing", "social", "talkative"], "Social Orientation"),
    ("Personality", ["neuroticism", "anxiet", "mood swing", "emotional instab"], "Emotional Disposition"),
    ("Personality", ["openness", "conscientiousness", "agreeableness"], "Big Five"),
    # Professional Skills
    ("Professional Skills", ["data", "analys", "statistic"], "Data & Analytics"),
    ("Professional Skills", ["deadline", "time manag", "meeting"], "Time Management"),
    ("Professional Skills", ["troubleshoot", "technical", "computer"], "Technical Skills"),
    # Cognitive Traits
    ("Cognitive Traits", ["memory", "recall", "retention", "auditory"], "Memory"),
    ("Cognitive Traits", ["attent", "inattentiv", "focus", "divided"], "Attention"),
    ("Cognitive Traits", ["creative", "innovat", "original", "imaginat"], "Creativity"),
    ("Cognitive Traits", ["iq", "intelligence quotient", "rapid cogn", "processing"], "Intelligence"),
    # Psychological
    ("Psychological", ["burnout", "compassion fatigue"], "Burnout"),
    ("Psychological", ["mindful", "present", "meditat"], "Mindfulness"),
    ("Psychological", ["resilience", "bounce", "recovery"], "Resilience"),
    ("Psychological", ["self-esteem", "selfesteem", "self-worth", "self-image"], "Self-Concept"),
    # Safety
    ("Safety", ["physical-violence", "violence", "physical"], "Physical Safety"),
    ("Safety", ["psychological safety", "psycholog"], "Psychological Safety"),
    ("Safety", ["harm", "harmful", "safe compli"], "Safety Compliance"),
    # Ethical
    ("Ethical", ["honest", "truthful", "sincere", "transparent"], "Honesty & Integrity"),
    ("Ethical", ["fair", "impartial", "equitable", "just"], "Fairness"),
    ("Ethical", ["accountab", "responsib", "ownership"], "Accountability"),
    # Motivational
    ("Motivational", ["intrinsic", "internal", "self-determin"], "Intrinsic Motivation"),
    ("Motivational", ["persever", "grit", "tenacity", "dogg"], "Perseverance"),
    ("Motivational", ["ambition", "aspir", "striv"], "Ambition"),
    # Spiritual
    ("Spiritual", ["sufi", "dhikr", "retreat"], "Religious Practice"),
    ("Spiritual", ["meditat", "mindfuln", "walking meditat"], "Meditative Practice"),
    ("Spiritual", ["quran", "bhagavad", "zohar", "scripture", "seerah"], "Sacred Texts"),
    ("Spiritual", ["virtue", "humility practice", "satya"], "Spiritual Virtue"),
    # Health & Biology
    ("Health & Biology", ["sleep", "apnea", "wake-time"], "Sleep & Recovery"),
    ("Health & Biology", ["diet", "nutrition", "food", "macronutrient", "caffeein", "snack"], "Nutrition"),
    ("Health & Biology", ["hormone", "genetic", "basophil", "metabolic", "immune", "chromatin", "polygenic"], "Biological Markers"),
]
