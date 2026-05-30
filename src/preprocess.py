"""
Preprocessing module for Conversation Evaluation System.
Loads the raw facets CSV, cleans and enriches it with descriptions,
categories, keywords, examples and embedding_text columns.
Saves the result as data/enriched_facets.csv.
"""

import re
import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np

# Import taxonomy from central config
from config import (
    CATEGORY_TAXONOMY,
    ORDERED_CATEGORIES,
    SUBCATEGORY_RULES,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_CSV = BASE_DIR / "data" / "Facets Assignment.csv"
ENRICHED_CSV = BASE_DIR / "data" / "enriched_facets.csv"

# ---------------------------------------------------------------------------
# Rich knowledge-base: category + keywords + description + examples
# for selected well-known facets.  Unknown facets get auto-generated values.
# ---------------------------------------------------------------------------
FACET_KNOWLEDGE: dict[str, dict] = {
    # Personality
    "risktaking": {
        "category": "Personality",
        "description": "Measures willingness to take uncertain actions despite possible negative outcomes.",
        "keywords": "risk, uncertainty, courage, boldness, adventurousness",
        "examples": "Started a company despite uncertainty. Invested savings in a new venture.",
    },
    "naivety": {
        "category": "Personality",
        "description": "Tendency to trust others without sufficient critical evaluation; lack of worldly experience.",
        "keywords": "naive, gullible, trusting, innocent, inexperienced",
        "examples": "Believed a scam email without questioning. Shared personal info with a stranger.",
    },
    "acidity": {
        "category": "Interpersonal",
        "description": "Tendency to express sharp, biting, or harsh remarks toward others.",
        "keywords": "sarcastic, harsh, cutting, biting, caustic",
        "examples": "Responded to feedback with a snarky comment. Made cutting jokes at others' expense.",
    },
    "democratic leadership": {
        "category": "Leadership",
        "description": "Leadership style that involves group decision-making and values team input.",
        "keywords": "democratic, collaborative, inclusive, participatory, consensus",
        "examples": "Held a team vote before deciding project direction. Sought feedback from all members.",
    },
    "common-sense": {
        "category": "Cognitive",
        "description": "Practical judgment in everyday situations based on lived experience.",
        "keywords": "practical, sensible, pragmatic, judgment, grounded",
        "examples": "Chose the simpler solution rather than over-engineering. Recognized an obvious safety risk.",
    },
    "hesitation": {
        "category": "Behavioral",
        "description": "Tendency to pause or delay before taking action due to uncertainty or fear.",
        "keywords": "hesitant, delay, indecision, pause, reluctance",
        "examples": "Waited weeks before sending an important email. Paused before making a commitment.",
    },
    "discontentment": {
        "category": "Emotional",
        "description": "Chronic dissatisfaction with one's circumstances or outcomes.",
        "keywords": "dissatisfied, unhappy, discontent, restless, unfulfilled",
        "examples": "Complained repeatedly about job conditions. Expressed frustration with current life.",
    },
    "overprotectiveness": {
        "category": "Interpersonal",
        "description": "Excessive shielding of others from perceived risks, often limiting their autonomy.",
        "keywords": "overprotective, controlling, sheltering, smothering, hovering",
        "examples": "Refused to let child try anything independently. Monitored adult partner constantly.",
    },
    "merriness": {
        "category": "Emotional",
        "description": "Natural tendency to be cheerful, lively, and in good spirits.",
        "keywords": "cheerful, merry, lighthearted, jolly, upbeat",
        "examples": "Laughed and joked during a stressful meeting. Brought an upbeat energy to any gathering.",
    },
    "emotionalism": {
        "category": "Emotional",
        "description": "Tendency to be governed by or express emotions intensely.",
        "keywords": "emotional, reactive, sensitive, expressive, passionate",
        "examples": "Cried during a work presentation. Shouted with excitement at minor good news.",
    },
    "self-improvement": {
        "category": "Motivational",
        "description": "Drive to continuously develop skills, habits, and personal qualities.",
        "keywords": "growth, learning, development, improvement, progress",
        "examples": "Read a book every week. Took online courses to upgrade skills.",
    },
    "assertiveness": {
        "category": "Interpersonal",
        "description": "Ability to express needs and opinions confidently without aggression.",
        "keywords": "assertive, confident, direct, clear, self-assured",
        "examples": "Stated boundaries firmly in a meeting. Negotiated salary with confidence.",
    },
    "compassion": {
        "category": "Interpersonal",
        "description": "Empathetic concern for the suffering of others accompanied by a desire to help.",
        "keywords": "compassionate, empathetic, caring, kind, supportive",
        "examples": "Volunteered at a shelter. Listened patiently to a grieving friend.",
    },
    "leadership": {
        "category": "Leadership",
        "description": "Ability to guide, inspire, and influence others toward a common goal.",
        "keywords": "lead, guide, inspire, vision, direction, influence",
        "examples": "Organized a team to meet a tight deadline. Mentored junior colleagues.",
    },
    "empathy": {
        "category": "Interpersonal",
        "description": "Capacity to understand and share the feelings of another person.",
        "keywords": "empathy, understanding, perspective, feelings, connection",
        "examples": "Acknowledged a colleague's frustration before offering advice. Put themselves in another's shoes.",
    },
    "creativity": {
        "category": "Cognitive",
        "description": "Ability to generate novel and useful ideas, solutions, or artistic expressions.",
        "keywords": "creative, innovative, imaginative, original, inventive",
        "examples": "Proposed an unconventional solution to a recurring problem. Designed a unique product concept.",
    },
    "openness": {
        "category": "Personality",
        "description": "Willingness to explore new ideas, experiences, and perspectives.",
        "keywords": "open, curious, explorative, broad-minded, receptive",
        "examples": "Tried a completely new cuisine without hesitation. Welcomed an opposing viewpoint.",
    },
    "conscientiousness": {
        "category": "Personality",
        "description": "Tendency to be organized, dependable, and diligent in tasks.",
        "keywords": "conscientious, organized, diligent, responsible, thorough",
        "examples": "Always met deadlines. Kept meticulous notes during meetings.",
    },
    "neuroticism": {
        "category": "Personality",
        "description": "Tendency to experience negative emotions such as anxiety, anger, or depression.",
        "keywords": "anxious, nervous, worried, emotional instability, mood swings",
        "examples": "Became very anxious before presentations. Felt depressed after minor setbacks.",
    },
    "perseverance": {
        "category": "Motivational",
        "description": "Continued effort to achieve a goal despite difficulties or delays.",
        "keywords": "persevere, persistence, determination, grit, tenacity",
        "examples": "Kept applying for jobs after 50 rejections. Practiced daily for years to master a skill.",
    },
    "honesty": {
        "category": "Ethical",
        "description": "Commitment to truthfulness and transparency in communication and actions.",
        "keywords": "honest, truthful, transparent, sincere, integrity",
        "examples": "Admitted a mistake at work without being asked. Gave candid feedback to a peer.",
    },
    "independence": {
        "category": "Personality",
        "description": "Preference for self-reliance and making decisions without external influence.",
        "keywords": "independent, self-reliant, autonomous, self-sufficient, free-thinking",
        "examples": "Made career decisions without seeking approval. Preferred working alone.",
    },
    "impulsivity": {
        "category": "Behavioral",
        "description": "Tendency to act on impulse without adequate forethought or consideration.",
        "keywords": "impulsive, spontaneous, reactive, hasty, reckless",
        "examples": "Quit a job in a moment of anger. Bought an expensive item on a whim.",
    },
    "patience": {
        "category": "Emotional",
        "description": "Ability to tolerate delay, problems, or suffering without becoming annoyed.",
        "keywords": "patient, calm, tolerant, composed, enduring",
        "examples": "Waited calmly through a long queue. Listened to a repetitive story without interrupting.",
    },
    "collaboration": {
        "category": "Interpersonal",
        "description": "Ability to work effectively and cooperatively with others toward shared goals.",
        "keywords": "collaborate, teamwork, cooperation, joint effort, synergy",
        "examples": "Integrated input from multiple team members. Shared credit for joint work.",
    },
    "decisiveness": {
        "category": "Cognitive",
        "description": "Ability to make decisions quickly and with confidence.",
        "keywords": "decisive, confident, quick decision, resolute, clear-minded",
        "examples": "Quickly chose a vendor after brief analysis. Made a firm call under pressure.",
    },
    "adaptability": {
        "category": "Behavioral",
        "description": "Capacity to adjust effectively to new conditions or unexpected changes.",
        "keywords": "adaptable, flexible, versatile, agile, change-ready",
        "examples": "Thrived after a sudden reorganization. Quickly learned a new tech stack.",
    },
    "selfesteem": {
        "category": "Psychological",
        "description": "Overall subjective emotional evaluation of one's own worth.",
        "keywords": "self-esteem, confidence, self-worth, self-respect, self-image",
        "examples": "Confidently presented despite criticism. Did not let failure define self-worth.",
    },
    "resilience": {
        "category": "Psychological",
        "description": "Ability to recover quickly from difficulties and setbacks.",
        "keywords": "resilient, bounce back, recovery, robust, strong",
        "examples": "Rebuilt after business failure. Maintained focus through personal hardship.",
    },
    "integrity": {
        "category": "Ethical",
        "description": "Adherence to moral and ethical principles; soundness of moral character.",
        "keywords": "integrity, ethics, principled, moral, trustworthy",
        "examples": "Refused a bribe despite pressure. Kept a promise at personal cost.",
    },
    "curiosity": {
        "category": "Cognitive",
        "description": "Strong desire to learn, know, or understand new things.",
        "keywords": "curious, inquisitive, questioning, interested, explorative",
        "examples": "Asked probing questions in every meeting. Read widely across unrelated fields.",
    },
    "motivation": {
        "category": "Motivational",
        "description": "Internal drive that propels action toward achieving goals.",
        "keywords": "motivated, driven, goal-oriented, ambitious, purposeful",
        "examples": "Stayed late to complete an important project. Set and tracked personal goals consistently.",
    },
    "humor": {
        "category": "Interpersonal",
        "description": "Capacity to perceive, appreciate, and express what is funny.",
        "keywords": "funny, witty, humorous, playful, comedic",
        "examples": "Lightened a tense situation with a well-timed joke. Wrote witty commentary.",
    },
    "discipline": {
        "category": "Behavioral",
        "description": "Ability to control oneself and follow rules and routines consistently.",
        "keywords": "disciplined, self-control, routine, structured, focused",
        "examples": "Exercised every morning for five years. Maintained strict budgeting habits.",
    },
    "accountability": {
        "category": "Ethical",
        "description": "Taking responsibility for one's actions and their outcomes.",
        "keywords": "accountable, responsible, ownership, transparency, commitment",
        "examples": "Owned up to a mistake that cost the team time. Delivered on every commitment made.",
    },
    "innovation": {
        "category": "Cognitive",
        "description": "Ability to introduce new ideas, methods, or products.",
        "keywords": "innovate, novel, disruptive, creative, pioneering",
        "examples": "Built an entirely new product category. Proposed a process that cut costs by 40%.",
    },
    "optimism": {
        "category": "Emotional",
        "description": "Tendency to expect the best possible outcome in any situation.",
        "keywords": "optimistic, hopeful, positive, upbeat, confident",
        "examples": "Saw opportunity in a crisis. Maintained confidence during a difficult project.",
    },
    "pessimism": {
        "category": "Emotional",
        "description": "Tendency to expect the worst possible outcome and focus on negatives.",
        "keywords": "pessimistic, negative, doubtful, cynical, hopeless",
        "examples": "Assumed a new product would fail. Focused on obstacles rather than solutions.",
    },
    "warmth": {
        "category": "Interpersonal",
        "description": "Friendliness, affection, and care shown toward others.",
        "keywords": "warm, friendly, caring, affectionate, approachable",
        "examples": "Greeted colleagues by name each morning. Offered help without being asked.",
    },
    "critical thinking": {
        "category": "Cognitive",
        "description": "Ability to analyze facts objectively and form a reasoned judgment.",
        "keywords": "critical, analytical, logical, reasoning, evaluation",
        "examples": "Questioned a flawed assumption in a business plan. Identified bias in a research study.",
    },
    "conflict resolution": {
        "category": "Interpersonal",
        "description": "Ability to facilitate the peaceful ending of disputes.",
        "keywords": "conflict, mediation, resolution, negotiation, peace",
        "examples": "Mediated a dispute between two team members. Proposed a compromise that satisfied both sides.",
    },
    "emotional intelligence": {
        "category": "Psychological",
        "description": "Ability to recognize, understand, and manage one's own and others' emotions.",
        "keywords": "EQ, emotional awareness, self-regulation, empathy, social skills",
        "examples": "Noticed a colleague's distress before being told. De-escalated a tense situation.",
    },
    "spiritual intelligence": {
        "category": "Spiritual",
        "description": "Capacity for meaning-making, ethical reflection, and connection to transcendent values.",
        "keywords": "spiritual, meaning, purpose, transcendence, values",
        "examples": "Reflected on the deeper purpose of their work. Found meaning in adversity.",
    },
    "humility": {
        "category": "Character",
        "description": "Modest view of one's own importance; openness to learning from others.",
        "keywords": "humble, modest, open, learning, unpretentious",
        "examples": "Acknowledged gaps in knowledge. Thanked critics for pointing out flaws.",
    },
    "generosity": {
        "category": "Character",
        "description": "Willingness to give freely of one's time, money, or resources.",
        "keywords": "generous, giving, charitable, philanthropic, sharing",
        "examples": "Donated a significant portion of income. Freely shared expertise with peers.",
    },
    "fairness": {
        "category": "Ethical",
        "description": "Treatment of all individuals without favoritism or discrimination.",
        "keywords": "fair, impartial, just, equitable, unbiased",
        "examples": "Applied the same standards to all team members. Gave equal opportunity in decisions.",
    },
    "courage": {
        "category": "Character",
        "description": "Ability to face danger, uncertainty, or difficulty with confidence.",
        "keywords": "brave, courageous, bold, fearless, daring",
        "examples": "Spoke up against an unethical practice at work. Made a difficult decision under pressure.",
    },
    "ambition": {
        "category": "Motivational",
        "description": "Strong desire to achieve success, power, or distinction.",
        "keywords": "ambitious, driven, goal-setting, aspiring, striving",
        "examples": "Set stretch goals every year. Pursued leadership roles actively.",
    },
    "empowerment": {
        "category": "Leadership",
        "description": "Enabling others to act with authority and confidence in their own capabilities.",
        "keywords": "empower, delegate, trust, autonomy, capability",
        "examples": "Gave team members ownership of key decisions. Coached rather than directed.",
    },
    "mindfulness": {
        "category": "Psychological",
        "description": "Non-judgmental awareness of the present moment.",
        "keywords": "mindful, present, awareness, meditation, conscious",
        "examples": "Practiced daily meditation. Stayed fully attentive during conversations.",
    },
    "gratitude": {
        "category": "Character",
        "description": "Recognition and appreciation of the good received from others and life.",
        "keywords": "grateful, thankful, appreciation, recognition, acknowledgment",
        "examples": "Thanked team members publicly. Kept a daily gratitude journal.",
    },
    "social intelligence": {
        "category": "Interpersonal",
        "description": "Ability to understand and manage social situations effectively.",
        "keywords": "social, perceptive, interpersonal, reading people, networking",
        "examples": "Navigated office politics smoothly. Built rapport quickly with strangers.",
    },
    "problem solving": {
        "category": "Cognitive",
        "description": "Ability to find effective solutions to complex or novel problems.",
        "keywords": "solve, solution, analytical, logical, troubleshoot",
        "examples": "Devised a creative fix for a production bug. Designed a new workflow to eliminate bottlenecks.",
    },
    "communication": {
        "category": "Interpersonal",
        "description": "Ability to convey information clearly and effectively to others.",
        "keywords": "communicate, articulate, clear, concise, expressive",
        "examples": "Explained a complex concept in simple terms. Wrote a clear and compelling report.",
    },
    "strategic thinking": {
        "category": "Cognitive",
        "description": "Ability to plan with long-term perspective and anticipate consequences.",
        "keywords": "strategic, planning, foresight, vision, long-term",
        "examples": "Mapped a 5-year product roadmap. Anticipated market shifts before they occurred.",
    },
    "selfcontrol": {
        "category": "Behavioral",
        "description": "Ability to regulate one's own impulses and emotions in challenging situations.",
        "keywords": "self-control, restraint, regulation, discipline, composure",
        "examples": "Stayed calm during an angry confrontation. Resisted spending beyond budget.",
    },
    "selfdirectedness": {
        "category": "Psychological",
        "description": "Ability to regulate behavior according to personally chosen goals and values.",
        "keywords": "self-directed, autonomous, purposeful, goal-driven, self-reliant",
        "examples": "Set and followed personal development plans. Chose career path independently.",
    },
    "agreeableness": {
        "category": "Personality",
        "description": "Tendency to be cooperative, trusting, and pleasant in social interactions.",
        "keywords": "agreeable, cooperative, pleasant, trusting, accommodating",
        "examples": "Went along with the group to maintain harmony. Smiled and agreed even when uncertain.",
    },
    "extraversion": {
        "category": "Personality",
        "description": "Tendency to seek stimulation in the company of others; sociable and outgoing.",
        "keywords": "extrovert, social, outgoing, energetic, talkative",
        "examples": "Thrived in large social gatherings. Initiated conversations with strangers easily.",
    },
    "introversion": {
        "category": "Personality",
        "description": "Preference for solitary activities and subdued social environments.",
        "keywords": "introvert, quiet, reserved, reflective, solitary",
        "examples": "Preferred one-on-one conversations. Recharged by spending time alone.",
    },
}

# ---------------------------------------------------------------------------
# Legacy → canonical category name mapping
# (old preprocess categories → new taxonomy keys)
# ---------------------------------------------------------------------------
_LEGACY_CAT_MAP: dict[str, str] = {
    "Emotional": "Emotion",
    "Cognitive": "Cognitive Traits",
    "Interpersonal": "Social Skills",
    "Behavioral": "Behavioral Traits",
    "Motivational": "Motivational",
    "Creative": "Cognitive Traits",
    "Quantitative": "Reasoning",
    "Cultural": "Social Skills",
    "Professional": "Professional Skills",
    "Financial": "Professional Skills",
    "Technology": "Professional Skills",
    "Environmental": "Behavioral Traits",
    "Travel": "Behavioral Traits",
    "Lifestyle": "Behavioral Traits",
    "Character": "Ethical",
    "General": "Behavioral Traits",
}

# Also remap knowledge-base entries that used old category names
_KB_CAT_REMAP: dict[str, str] = {
    "Interpersonal": "Social Skills",
    "Emotional": "Emotion",
    "Cognitive": "Cognitive Traits",
    "Behavioral": "Behavioral Traits",
    "Motivational": "Motivational",
    "Psychological": "Psychological",
    "Ethical": "Ethical",
    "Leadership": "Leadership",
    "Character": "Ethical",
    "Spiritual": "Spiritual",
}

DEFAULT_CATEGORY = "Behavioral Traits"  # No more "General"

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _normalize_name(raw: str) -> str:
    """Strip trailing colons, extra whitespace, and numeric prefixes."""
    name = raw.strip()
    # Remove leading numeric codes like "800. " or "644. "
    name = re.sub(r"^\d+\.\s*", "", name)
    # Remove trailing colon
    name = name.rstrip(":")
    # Collapse multiple spaces
    name = re.sub(r"\s{2,}", " ", name).strip()
    return name


def _infer_category(facet_name: str) -> str:
    """Infer canonical category from the config taxonomy keyword lists."""
    lower = facet_name.lower()
    for cat_name in ORDERED_CATEGORIES:
        cat_info = CATEGORY_TAXONOMY[cat_name]
        if any(kw in lower for kw in cat_info["keywords"]):
            return cat_name
    return DEFAULT_CATEGORY


def _infer_subcategory(facet_name: str, category: str) -> str:
    """Infer subcategory from SUBCATEGORY_RULES, else pick first from taxonomy."""
    lower = facet_name.lower()
    for rule_cat, kw_list, subcategory in SUBCATEGORY_RULES:
        if rule_cat == category and any(kw in lower for kw in kw_list):
            return subcategory
    # Fallback: first subcategory in the taxonomy definition
    cat_info = CATEGORY_TAXONOMY.get(category, {})
    subcats = cat_info.get("subcategories", [])
    return subcats[0] if subcats else "General"


def _build_keywords(facet_name: str, category: str) -> str:
    words = [w for w in re.split(r"[\s\-_/()]+", facet_name.lower()) if len(w) > 2]
    base = list(dict.fromkeys(words))  # deduplicate preserving order
    extras = {
        "Leadership": ["guidance", "direction", "influence"],
        "Emotional": ["feeling", "affect", "mood"],
        "Cognitive": ["thinking", "reasoning", "analysis"],
        "Interpersonal": ["social", "interaction", "relationship"],
        "Ethical": ["moral", "values", "integrity"],
        "Motivational": ["drive", "goal", "ambition"],
        "Spiritual": ["meaning", "transcendence", "practice"],
        "Health & Biology": ["wellbeing", "physiology", "health"],
        "Personality": ["trait", "character", "disposition"],
        "Psychological": ["mental", "wellbeing", "self"],
        "Quantitative": ["numeric", "measure", "data"],
        "Cultural": ["culture", "identity", "diversity"],
        "Creative": ["creativity", "imagination", "design"],
        "Behavioral": ["habit", "action", "pattern"],
        "Professional": ["career", "work", "skill"],
        "Financial": ["money", "resource", "economic"],
        "Technology": ["digital", "software", "innovation"],
        "Environmental": ["ecology", "nature", "sustainability"],
        "Travel": ["exploration", "journey", "adventure"],
        "Lifestyle": ["daily life", "habits", "preferences"],
        "General": ["behavior", "tendency", "measure"],
    }
    extra = extras.get(category, ["tendency", "measure"])
    combined = base + [e for e in extra if e not in base]
    return ", ".join(combined[:8])


def _build_description(facet_name: str, category: str) -> str:
    templates = {
        "Leadership": f"Measures the degree to which a person demonstrates {facet_name.lower()} in guiding or influencing others.",
        "Emotional": f"Captures the intensity and frequency of {facet_name.lower()} as an emotional state or tendency.",
        "Cognitive": f"Assesses the capacity for {facet_name.lower()} in processing information and solving problems.",
        "Interpersonal": f"Evaluates how strongly {facet_name.lower()} manifests in social and interpersonal interactions.",
        "Ethical": f"Reflects the degree to which {facet_name.lower()} guides moral decisions and behavior.",
        "Motivational": f"Measures the strength of {facet_name.lower()} as an internal motivational driver.",
        "Spiritual": f"Quantifies the depth and regularity of {facet_name.lower()} within spiritual or religious practice.",
        "Health & Biology": f"Represents the level or presence of {facet_name.lower()} as a biological or health-related measure.",
        "Personality": f"Describes the stable tendency toward {facet_name.lower()} as a core personality trait.",
        "Psychological": f"Captures the psychological construct of {facet_name.lower()} affecting well-being and behavior.",
        "Quantitative": f"A numeric measure of {facet_name.lower()} that can be quantified on a defined scale.",
        "Cultural": f"Reflects the influence of {facet_name.lower()} on cultural identity and behavior.",
        "Creative": f"Assesses how {facet_name.lower()} drives creative output and artistic expression.",
        "Behavioral": f"Measures the frequency and strength of {facet_name.lower()} as a behavioral pattern.",
        "Professional": f"Evaluates {facet_name.lower()} as it appears in professional and work contexts.",
        "Financial": f"Captures {facet_name.lower()} as it relates to financial decision-making and economic behavior.",
        "Technology": f"Assesses the extent of {facet_name.lower()} in digital and technological contexts.",
        "Environmental": f"Measures the degree of {facet_name.lower()} in environmental awareness and sustainable behavior.",
        "Travel": f"Evaluates {facet_name.lower()} in the context of travel experience and exploration.",
        "Lifestyle": f"Captures {facet_name.lower()} as a key dimension of personal lifestyle choices and habits.",
        "General": f"A multidimensional measure of {facet_name.lower()} reflecting its broad influence on behavior and cognition.",
    }
    return templates.get(category, templates["General"])


def _build_examples(facet_name: str, category: str) -> str:
    fname_lower = facet_name.lower()
    templates = {
        "Leadership": [
            f"Demonstrated strong {fname_lower} by rallying the team during a crisis.",
            f"Applied {fname_lower} when reorganizing the department.",
        ],
        "Emotional": [
            f"Showed high {fname_lower} when discussing a painful personal event.",
            f"Expressed {fname_lower} openly in a group therapy session.",
        ],
        "Cognitive": [
            f"Used {fname_lower} to find an error in a complex dataset.",
            f"Applied {fname_lower} to solve a multi-step problem efficiently.",
        ],
        "Interpersonal": [
            f"Exhibited {fname_lower} by listening carefully before responding.",
            f"Demonstrated {fname_lower} in a cross-cultural team setting.",
        ],
        "Ethical": [
            f"Invoked {fname_lower} when refusing an unethical request.",
            f"Demonstrated {fname_lower} by disclosing a conflict of interest.",
        ],
        "Motivational": [
            f"High {fname_lower} drove consistent effort toward a long-term goal.",
            f"Channeled {fname_lower} into completing a challenging certification.",
        ],
        "Spiritual": [
            f"Practised {fname_lower} daily as part of a religious routine.",
            f"Found strength through {fname_lower} during a difficult period.",
        ],
        "Health & Biology": [
            f"{fname_lower} was measured as part of a routine health screening.",
            f"Changes in {fname_lower} were tracked over a six-month period.",
        ],
        "Personality": [
            f"High {fname_lower} was evident from early childhood observations.",
            f"{fname_lower} remained stable across diverse life situations.",
        ],
        "Psychological": [
            f"{fname_lower} improved significantly following therapy.",
            f"Low {fname_lower} was linked to reduced well-being in a study.",
        ],
        "General": [
            f"High {fname_lower} was observed in multiple interaction scenarios.",
            f"{fname_lower} played a key role in the outcome of the conversation.",
        ],
    }
    examples = templates.get(category, templates["General"])
    return " ".join(examples)


def _build_embedding_text(facet_name: str, description: str, keywords: str, category: str) -> str:
    return (
        f"{facet_name} {category.lower()} {description} {keywords}"
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def load_raw(path: Path = RAW_CSV) -> pd.DataFrame:
    """Load and do a first-pass clean of the raw CSV."""
    logger.info("Loading raw CSV from %s", path)
    df = pd.read_csv(path, header=0)
    # The CSV has a single column named 'Facets'
    col = df.columns[0]
    df = df.rename(columns={col: "raw_name"})
    logger.info("Loaded %d rows", len(df))
    return df


def clean_facets(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize names and drop duplicates / empty rows."""
    logger.info("Cleaning facet names …")
    df = df.copy()
    df["facet_name"] = df["raw_name"].astype(str).apply(_normalize_name)

    # Drop empty or single-character entries
    df = df[df["facet_name"].str.len() > 1].copy()

    # Drop known header-like rows
    HEADER_LIKE = {"facets", "nan", "", "none"}
    df = df[~df["facet_name"].str.lower().isin(HEADER_LIKE)].copy()

    # Drop duplicates (case-insensitive)
    df["facet_name_lower"] = df["facet_name"].str.lower().str.strip()
    df = df.drop_duplicates(subset=["facet_name_lower"]).copy()
    df = df.drop(columns=["facet_name_lower", "raw_name"])

    df = df.reset_index(drop=True)
    df.insert(0, "facet_id", range(1, len(df) + 1))

    logger.info("After cleaning: %d unique facets", len(df))
    return df


def enrich_facets(df: pd.DataFrame) -> pd.DataFrame:
    """Add description, category, subcategory, keywords, examples, embedding_text."""
    logger.info("Enriching facets with taxonomy …")

    categories: list[str] = []
    subcategories: list[str] = []
    descriptions: list[str] = []
    keywords_list: list[str] = []
    examples_list: list[str] = []
    embedding_texts: list[str] = []

    general_count = 0

    for _, row in df.iterrows():
        name: str = row["facet_name"]
        key: str = name.lower().strip().rstrip(":")

        # --- Knowledge base lookup (exact then partial) ---
        kb_entry: Optional[dict] = FACET_KNOWLEDGE.get(key)
        if kb_entry is None:
            for kb_key, kb_val in FACET_KNOWLEDGE.items():
                if kb_key in key or key in kb_key:
                    kb_entry = kb_val
                    break

        if kb_entry:
            # Remap legacy KB category names to canonical taxonomy
            raw_cat = kb_entry["category"]
            cat = _KB_CAT_REMAP.get(raw_cat, raw_cat)
            # Ensure it's a known canonical category
            if cat not in CATEGORY_TAXONOMY:
                cat = _infer_category(name)
            desc = kb_entry["description"]
            kw = kb_entry["keywords"]
            ex = kb_entry["examples"]
        else:
            cat = _infer_category(name)
            desc = _build_description(name, cat)
            kw = _build_keywords(name, cat)
            ex = _build_examples(name, cat)

        # Build subcategory
        subcat = _infer_subcategory(name, cat)

        emb_text = _build_embedding_text(name, desc, kw, cat)

        if cat not in CATEGORY_TAXONOMY:
            general_count += 1

        categories.append(cat)
        subcategories.append(subcat)
        descriptions.append(desc)
        keywords_list.append(kw)
        examples_list.append(ex)
        embedding_texts.append(emb_text)

    df = df.copy()
    df["category"] = categories
    df["subcategory"] = subcategories
    df["description"] = descriptions
    df["keywords"] = keywords_list
    df["examples"] = examples_list
    df["embedding_text"] = embedding_texts

    cat_dist = df["category"].value_counts().to_dict()
    logger.info("Category distribution: %s", cat_dist)
    if general_count:
        logger.warning("%d facets could not be classified into taxonomy.", general_count)

    return df


def save_enriched(df: pd.DataFrame, path: Path = ENRICHED_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved enriched facets to %s (%d rows)", path, len(df))


def run_pipeline() -> pd.DataFrame:
    """Full preprocessing pipeline."""
    df_raw = load_raw()
    df_clean = clean_facets(df_raw)
    df_enriched = enrich_facets(df_clean)
    save_enriched(df_enriched)
    logger.info("Preprocessing complete.")
    return df_enriched


if __name__ == "__main__":
    df = run_pipeline()
    print(df.head(10).to_string())
