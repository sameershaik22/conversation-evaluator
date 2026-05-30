"""
src/generate_architecture.py — Automatic Architecture Diagram Generator.

Programmatically draws a premium, dark-themed glassmorphism flowchart diagram
representing the Conversation Evaluation System's pipelines and saves it to docs/architecture.png.
"""

import logging
from pathlib import Path
import sys

# Allow running from project root
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import DOCS_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
logger = logging.getLogger(__name__)


def generate_diagram(output_path: Path = None) -> Path:
    if output_path is None:
        output_path = DOCS_DIR / "architecture.png"
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as exc:
        logger.error("Pillow (PIL) is required to generate the architecture diagram. Please run: pip install Pillow")
        raise exc

    logger.info("Generating architecture flowchart at %s ...", output_path)

    # 1. Image Settings
    width, height = 800, 960
    # Deep slate background (#0d0d1a)
    bg_color = (13, 13, 26)
    img = Image.new("RGBA", (width, height), bg_color)
    draw = ImageDraw.Draw(img)

    # 2. Fonts Loading (tries system fonts, falls back to default)
    font_title = None
    font_box = None
    font_desc = None

    font_candidates = [
        "Arial.ttf", "arial.ttf",
        "Helvetica.ttf", "helvetica.ttf",
        "DejaVuSans.ttf", "LiberationSans-Regular.ttf"
    ]
    
    for f_name in font_candidates:
        try:
            font_title = ImageFont.truetype(f_name, 24)
            font_box = ImageFont.truetype(f_name, 16)
            font_desc = ImageFont.truetype(f_name, 12)
            logger.info("Loaded TTF font: %s", f_name)
            break
        except Exception:
            continue

    if font_title is None:
        logger.warning("TTF fonts not found. Falling back to default bitmap font (renders simple text).")
        font_box = font_desc = font_title = ImageFont.load_default()

    # 3. Draw Title Header
    header_title = "CONVERSATION EVALUATION SYSTEM"
    header_subtitle = "Pipeline Architecture (MiniLM Embedding + FAISS Retrieval + Qwen2-7B)"
    
    # Title Box background glow
    draw.rectangle([0, 0, width, 80], fill=(22, 22, 45))
    draw.text((width // 2, 25), header_title, fill=(167, 139, 250), font=font_title, anchor="mm")
    draw.text((width // 2, 55), header_subtitle, fill=(200, 200, 220), font=font_desc, anchor="mm")
    draw.line([0, 80, width, 80], fill=(99, 102, 241), width=2)

    # 4. Define Boxes (Flowchart Nodes)
    # y coordinates and labels
    boxes = [
        {
            "title": "1. CONVERSATION INPUT",
            "desc": "Raw transcript snippet (User + Assistant conversational exchange)",
            "color": (99, 102, 241),  # Indigo
        },
        {
            "title": "2. sentence-transformers/all-MiniLM-L6-v2",
            "desc": "Converts conversation into dense, L2-normalized semantic vector (384-dim)",
            "color": (56, 189, 248),  # Sky Blue
        },
        {
            "title": "3. FAISS VECTOR INDEX (L2 FLAT)",
            "desc": "Executes O(log N) cosine similarity search over enriched facet embeddings",
            "color": (16, 185, 129),  # Emerald Green
        },
        {
            "title": "4. RETRIEVED TOP-K RELEVANT FACETS",
            "desc": f"Filters most relevant psychological traits (cosine sim >= threshold)",
            "color": (245, 158, 11),  # Amber
        },
        {
            "title": "5. QWEN2-7B-INSTRUCT SCORING ENGINE",
            "desc": "Parallel batched calls evaluate retrieved facets via structured JSON-array prompt",
            "color": (139, 92, 246),  # Purple
        },
        {
            "title": "6. SCORING & COMPONENT CONFIDENCE",
            "desc": "Confidence = 70% LLM confidence + 30% FAISS Retrieval similarity score",
            "color": (236, 72, 153),  # Pink
        },
        {
            "title": "7. CATEGORY & SUBCATEGORY AGGREGATION",
            "desc": "Groups facet scores, confidence, and metrics into hierarchical taxonomy categories",
            "color": (14, 165, 233),  # Light Blue
        },
        {
            "title": "8. PRODUCTION INTERFACES (UI + REST API)",
            "desc": "Interactive Multi-Page Streamlit App + Production FastAPI Service",
            "color": (244, 63, 94),  # Rose
        }
    ]

    # Calculate Y coordinates dynamically
    box_height = 65
    box_width = 560
    start_y = 110
    spacing = 100  # distance from center to center

    x0 = (width - box_width) // 2
    x1 = x0 + box_width

    # 5. Draw Boxes and Connecting Arrows
    for i, box in enumerate(boxes):
        y0 = start_y + (i * spacing)
        y1 = y0 + box_height
        
        # Glow border
        border_col = box["color"]
        fill_col = (box["color"][0] // 5, box["color"][1] // 5, box["color"][2] // 5, 200) # subtle dark version
        
        # Draw box
        draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=fill_col, outline=border_col, width=2)
        
        # Draw text labels
        draw.text(((x0 + x1) // 2, y0 + 18), box["title"], fill=(255, 255, 255), font=font_box, anchor="mm")
        draw.text(((x0 + x1) // 2, y0 + 44), box["desc"], fill=(200, 200, 200), font=font_desc, anchor="mm")

        # Draw down arrow if not last box
        if i < len(boxes) - 1:
            arrow_start_y = y1
            arrow_end_y = start_y + ((i + 1) * spacing)
            arrow_center_x = width // 2
            
            # Line
            draw.line([arrow_center_x, arrow_start_y, arrow_center_x, arrow_end_y], fill=(150, 150, 160), width=2)
            
            # Arrow head
            ah_size = 6
            draw.polygon([
                arrow_center_x - ah_size, arrow_end_y - ah_size,
                arrow_center_x + ah_size, arrow_end_y - ah_size,
                arrow_center_x, arrow_end_y
            ], fill=(150, 150, 160))

    # 6. Save Diagram
    img.save(output_path, "PNG")
    logger.info("Saved complete flowchart image to %s", output_path)
    return output_path


if __name__ == "__main__":
    generate_diagram()
