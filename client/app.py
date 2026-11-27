import sys
from pathlib import Path

_client_dir = Path(__file__).resolve().parent
_project_root = _client_dir.parent
if str(_client_dir) not in sys.path:
    sys.path.insert(0, str(_client_dir))
if str(_project_root) not in sys.path:
    sys.path.append(str(_project_root))

import streamlit as st
from components.chatUI import (
    handle_incoming_chat_turn,
    render_chat,
    render_chat_followup_chips,
)
from components.dashboard import render_dashboard
from components.diet_precautions import render_diet_and_precautions
from components.disclaimer import render_disclaimer_banner
from components.doctor_questions import render_doctor_questions
from components.history_download import render_history_download
from components.upload import render_uploader_sidebar
from components.verification import render_verification_screen
from theme import get_theme_css

try:
    from config import is_demo_mode
    from utils.api import get_report_state_api
    from utils.routing import NAV_SECTIONS, extract_param_value, normalize_section, resolve_route_from_state
except ImportError:
    from client.config import is_demo_mode
    from client.utils.api import get_report_state_api
    from client.utils.routing import NAV_SECTIONS, extract_param_value, normalize_section, resolve_route_from_state


# Page Configuration
st.set_page_config(
    page_title="CliniSight",
    page_icon=":material/health_and_safety:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Apply Central Theme Styling (CSS)
st.markdown(get_theme_css(), unsafe_allow_html=True)


def _restore_report_from_query_params() -> None:
    """Restore report state from ?report=<id> on fresh Streamlit session load."""
    if st.session_state.get("report_id"):
        return

    qp_report = extract_param_value(st.query_params, "report")
    if not qp_report:
        return

    ok, state_res = get_report_state_api(qp_report)
    not_found = isinstance(state_res, dict) and bool(state_res.get("not_found", False))
    route = resolve_route_from_state(
        query_params=st.query_params,
        has_session_report=False,
        fetched_state=state_res if ok and isinstance(state_res, dict) else None,
        fetch_ok=ok,
        not_found=not_found,
    )

    if route["action"] == "expired_clear":
        st.query_params.clear()
        st.session_state["expired_report_notice"] = route["notice"] or "This report is no longer available"
        return

    if route["action"] in {"verify", "dashboard"} and isinstance(state_res, dict):
        rep_data = state_res.get("report") or {}
        summary = state_res.get("summary") or rep_data.get("summary") or {}
        is_verified = route["action"] == "dashboard"

        st.session_state["report_id"] = qp_report
        st.session_state["report_data"] = rep_data
        st.session_state["verified_by_user"] = is_verified
        st.session_state["uploaded_filename"] = rep_data.get("filename") or "Report.pdf"
        st.session_state["upload_response"] = {
            "report_id": qp_report,
            "filename": rep_data.get("filename") or "Report.pdf",
            "patient": rep_data.get("patient"),
            "summary": summary,
            "verified_by_user": is_verified,
            "status": state_res.get("status"),
            "page_count": rep_data.get("page_count", 1),
            "needs_review_count": rep_data.get("needs_review_count", 0),
            "overall_coverage_pct": rep_data.get("overall_coverage_pct", 100.0),
            "quality_warnings": rep_data.get("quality_warnings", []),
            "page_dimensions": rep_data.get("page_dimensions", {}),
        }
        if is_verified:
            if state_res.get("insights"):
                st.session_state["insights"] = state_res["insights"]
            st.session_state["main_clinical_nav"] = route["section"] or "Overview"


def main():
    _restore_report_from_query_params()

    # Top Header with Theme-Adaptive Gradient Title
    st.markdown(
        """
        <div style="margin-bottom: 12px; text-align:center;">
            <h1 class="main-title">
                CliniSight
            </h1>
            <p class="main-subtitle">
                Understand your lab results in plain language.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 1. Mandatory Disclaimer Banner (+ Demo Mode banner when enabled)
    render_disclaimer_banner()
    if is_demo_mode():
        st.warning(
            "Demo: please upload only sample or fictional reports. Do not upload real medical information."
        )

    # 2. Sidebar Navigation & Upload Management
    render_uploader_sidebar()
    render_history_download()

    # 3. Main Workspace: Navigation or Hero Welcome
    report_id = st.session_state.get("report_id")

    if not report_id:
        expired_notice = st.session_state.pop("expired_report_notice", None)
        if expired_notice:
            st.warning(expired_notice)

        st.markdown(
            """
            <div style="background-color:#FFFFFF;border:1px solid #E1D4C2;border-radius:8px;padding:40px 32px;text-align:center;margin-top:20px;">
                <h3 style="color:#291C0E;font-family:'Source Serif 4',Georgia,serif;font-weight:600;font-size:1.4rem;margin-bottom:12px;">Upload your lab report</h3>
                <p style="color:#6E473B;max-width:560px;margin:0 auto 12px auto;font-size:0.95rem;line-height:1.6;">
                    Upload a PDF or a clear photo of your report. CliniSight reads the results,
                    checks them with you, and explains them in plain language.
                </p>
                <p style="color:#A78D78;font-size:0.85rem;margin:0;">PDF, JPG, PNG or HEIC &mdash; up to 25 MB</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        sample_pdf = _project_root / "samples" / "sample_blood_report.pdf"
        if sample_pdf.exists():
            st.markdown('<div style="height: 16px;"></div>', unsafe_allow_html=True)
            col_b1, col_b2, col_b3 = st.columns([1, 2, 1])
            with col_b2:
                if st.button(
                    "Try a sample report (synthetic data)",
                    key="btn_load_sample_main",
                    type="primary",
                    icon=":material/description:",
                    use_container_width=True,
                ):
                    with st.spinner("Loading synthetic sample report..."):
                        with open(sample_pdf, "rb") as f:
                            file_bytes = f.read()
                        try:
                            from utils.api import get_report_api, get_report_summary_api, upload_report_api
                        except ImportError:
                            from client.utils.api import get_report_api, get_report_summary_api, upload_report_api

                        ok, res = upload_report_api(file_bytes, sample_pdf.name)
                        if ok:
                            r_id = res["report_id"]
                            st.session_state["report_id"] = r_id
                            st.session_state["uploaded_filename"] = sample_pdf.name
                            st.session_state["uploaded_filenames"] = [sample_pdf.name]
                            st.session_state["upload_response"] = res
                            st.session_state["verify_has_unsaved_edits"] = False

                            st.query_params["report"] = r_id
                            if "section" in st.query_params:
                                del st.query_params["section"]

                            ok_rep, rep_data = get_report_api(r_id)
                            if ok_rep:
                                st.session_state["report_data"] = rep_data

                            is_verified = rep_data.get("verified_by_user", False) if ok_rep else False
                            st.session_state["verified_by_user"] = is_verified

                            if is_verified:
                                ok_sum, sum_data = get_report_summary_api(r_id)
                                if ok_sum:
                                    st.session_state["insights"] = sum_data
                            st.rerun()
                        else:
                            st.error(f"Analysis Failed: {res}")
    else:
        # Stage E: Human-In-The-Loop Verification Guard
        is_verified = st.session_state.get("verified_by_user", False)
        if not is_verified and st.session_state.get("report_data"):
            is_verified = st.session_state["report_data"].get("verified_by_user", False)

        if not is_verified:
            if st.query_params.get("report") != report_id:
                st.query_params["report"] = report_id
            render_verification_screen()
        else:
            # Navigation control: Overview, Ask questions, Diet and lifestyle, Doctor visit
            nav_sections = list(NAV_SECTIONS)
            default_section = normalize_section(
                st.session_state.get("main_clinical_nav") or extract_param_value(st.query_params, "section")
            )

            # Prefer st.segmented_control; fallback to horizontal st.radio if unavailable
            if hasattr(st, "segmented_control"):
                active_section = st.segmented_control(
                    "Clinical Sections",
                    options=nav_sections,
                    default=default_section,
                    label_visibility="collapsed",
                    key="main_clinical_nav",
                )
            else:
                active_section = st.radio(
                    "Clinical Sections",
                    options=nav_sections,
                    index=nav_sections.index(default_section),
                    horizontal=True,
                    label_visibility="collapsed",
                    key="main_clinical_nav",
                )

            active_section = normalize_section(active_section)
            if st.query_params.get("report") != report_id:
                st.query_params["report"] = report_id
            if st.query_params.get("section") != active_section:
                st.query_params["section"] = active_section

            # Render ONLY the selected section
            if active_section == "Overview":
                render_dashboard()
            elif active_section == "Ask questions":
                pending_query = render_chat()

                # Suggested follow-up chips right above the chat input
                followup_query = render_chat_followup_chips()

                # Caption directly above pinned input
                st.markdown(
                    '<p class="chat-input-caption">AI-generated explanation, not a diagnosis.</p>',
                    unsafe_allow_html=True,
                )

                # TOP LEVEL CALL: st.chat_input called ONLY when "Ask questions" is active
                # and ONLY at the top level of the main script body (not inside any containers)
                chat_is_generating = bool(st.session_state.get("chat_generating", False))
                user_input = st.chat_input(
                    placeholder="Ask Dr. Mira about this report...",
                    disabled=chat_is_generating,
                    key="top_level_chat_input",
                )

                target_query = user_input or pending_query or followup_query
                if target_query:
                    handle_incoming_chat_turn(target_query)
                    st.rerun()

            elif active_section == "Diet and lifestyle":
                render_diet_and_precautions()
            elif active_section == "Doctor visit":
                render_doctor_questions()


if __name__ == "__main__":
    main()