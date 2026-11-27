import textwrap
import streamlit as st


def render_disclaimer_banner():
    """Renders a compact neutral medical disclaimer notice with palette styling."""
    banner_html = textwrap.dedent("""
    <div style="background-color: #F3EBE0; border: 1px solid #E1D4C2; border-radius: 8px; padding: 10px 16px; margin-bottom: 20px; font-size: 0.84rem; color: #6E473B; line-height: 1.5;">
        <strong style="color: #291C0E;">Medical &amp; Clinical Disclaimer:</strong>
        This application is an AI-powered clinical laboratory explainer intended for informational and educational purposes only. It does <em>not</em> provide formal medical diagnoses, clinical determinations, or prescriptive treatment plans. Always consult your licensed physician or healthcare specialist to interpret your diagnostic results and before initiating any dietary or medical changes.
    </div>
    """).strip()
    st.markdown(banner_html, unsafe_allow_html=True)
