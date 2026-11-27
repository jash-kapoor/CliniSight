# Central design system and theme styles for the CliniSight client.
# This file defines the colour palette, typography, spacing and CSS tokens used
# throughout the Streamlit UI. All colours are defined to meet WCAG AA contrast.

from __future__ import annotations

# ---------------------------------------------------------------------------
# Palette definitions (exact hex values as provided by the user)
# ---------------------------------------------------------------------------
COLORS = {
    # Brand colours
    "espresso": "#291C0E",  # darkest – headings, primary text
    "cocoa": "#6E473B",    # primary buttons, accents
    "clay": "#A78D78",     # decorative accents only
    "taupe": "#BEB5A9",    # borders, dividers
    "sand": "#E1D4C2",     # lightest – background highlights
    # Derived neutrals
    "page_bg": "#FAF6F0",           # page background (light tint of sand)
    "surface": "#FFFFFF",          # cards, tables, inputs
    "subtle_surface": "#F3EBE0",   # secondary surfaces
    "subtle_surface_alt": "#E1D4C2",# stronger border colour
    "border": "#E1D4C2",
    "focus": "#6E473B",
}

# ---------------------------------------------------------------------------
# Status colour tokens (background / text / border)
# ---------------------------------------------------------------------------
STATUS = {
    "critical": {"bg": "#F8E3E0", "text": "#8F2323", "border": "#D9A3A0"},
    "high": {"bg": "#FBE9DC", "text": "#9A3F12", "border": "#E3B697"},
    "medium": {"bg": "#F7EDD0", "text": "#7A5A06", "border": "#E0CB8F"},
    "low": {"bg": "#E7ECF0", "text": "#405566", "border": "#B9C6D0"},
    "normal": {"bg": "#E3EEE5", "text": "#2F5E3F", "border": "#A9C7B2"},
    "info": {"bg": "#E4ECF3", "text": "#2D5273", "border": "#AFC4D8"},
}

# ---------------------------------------------------------------------------
# Typography tokens (font families and sizes)
# ---------------------------------------------------------------------------
TYPOGRAPHY = {
    "heading_family": """Source Serif 4, Georgia, serif""",
    "body_family": """Inter, system-ui, sans-serif""",
    "heading_size": "2rem",
    "section_heading_size": "1.4rem",
    "card_title_size": "1.1rem",
    "body_size": "1rem",
    "caption_size": "0.85rem",
}

# ---------------------------------------------------------------------------
# Helper to generate CSS using the tokens above
# ---------------------------------------------------------------------------
def get_theme_css() -> str:
    """Return CSS string injected into Streamlit via st.markdown(..., unsafe_allow_html=True).
    All selectors are scoped to Streamlit's generated class names where possible.
    """
    return f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Source+Serif+4:wght@400;600;700&display=swap');

    /* Global page background and text */
    html, body {{
        background-color: {COLORS['page_bg']};
        color: {COLORS['espresso']};
        font-family: {TYPOGRAPHY['body_family']};
        font-size: {TYPOGRAPHY['body_size']};
    }}

    /* Primary colour overrides for Streamlit's built‑in theme */
    [data-testid="stSidebar"] {{
        background-color: {COLORS['subtle_surface']};
        border-right: 1px solid {COLORS['border']};
    }}

    .main-title {{
        font-family: {TYPOGRAPHY['heading_family']};
        font-size: {TYPOGRAPHY['heading_size']};
        font-weight: 600;
        color: {COLORS['espresso']};
        text-align: center;
        margin-bottom: 0.5rem;
    }}
    .main-subtitle {{
        font-size: 0.92rem;
        color: {COLORS['cocoa']};
        opacity: 0.85;
        text-align: center;
        margin-bottom: 1rem;
    }}

    /* Cards / surfaces */
    .stCard, .card, .surface {{
        background-color: {COLORS['surface']};
        border: 1px solid {COLORS['border']};
        border-radius: 8px;
        padding: 1rem;
    }}

    /* Buttons */
    .stButton > button {{
        background-color: {COLORS['cocoa']};
        color: #FFFFFF;
        border: none;
        border-radius: 4px;
        padding: 0.5rem 1rem;
        font-family: {TYPOGRAPHY['body_family']};
    }}
    .stButton > button:hover {{
        background-color: {COLORS['espresso']};
    }}
    .stButton.secondary > button {{
        background-color: {COLORS['surface']};
        color: {COLORS['cocoa']};
        border: 1px solid {COLORS['cocoa']};
    }}
    .stButton.secondary > button:hover {{
        background-color: {COLORS['subtle_surface']};
    }}

    /* Input fields */
    input, textarea, .stTextInput > div > div > input {{
        background-color: {COLORS['surface']};
        border: 1px solid {COLORS['border']};
        border-radius: 8px;
        padding: 0.4rem 0.6rem;
        font-family: {TYPOGRAPHY['body_family']};
    }}
    input:focus, textarea:focus {{
        outline: 2px solid {COLORS['focus']};
        outline-offset: 2px;
    }}

    /* Chat message bubbles */
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
        background-color: {COLORS['subtle_surface']};
        border: 1px solid {COLORS['border']};
    }}
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {{
        background-color: transparent;
    }}

    /* Emergency banner */
    .chat-emergency-banner {{
        background-color: {STATUS['critical']['bg']};
        color: {STATUS['critical']['text']};
        border: 1px solid {STATUS['critical']['border']};
        border-left: 4px solid {COLORS['espresso']};
        border-radius: 6px;
        padding: 0.75rem 1rem;
        margin-bottom: 1rem;
    }}

    /* Focus-visible outline for accessibility */
    button:focus-visible, input:focus-visible, select:focus-visible, textarea:focus-visible, [tabindex]:focus-visible {{
        outline: 2px solid {COLORS['focus']} !important;
        outline-offset: 2px !important;
    }}
    </style>
    """
