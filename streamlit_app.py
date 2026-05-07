"""
XPharma GNN Interpretability — Streamlit Frontend
==================================================
Run with:
    streamlit run streamlit_app.py

Requires the FastAPI backend running at http://localhost:8000
  (start it with: uvicorn app:app --reload)
"""

import time
import streamlit as st
import requests
from datetime import datetime

# ── Config ────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="XPharma · GNN Interpretability",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Syne:wght@400;600;700;800&display=swap');

/* ── Root palette ── */
:root {
    --bg:        #080813;
    --surface:   #0d0d1c;
    --panel:     #10102a;
    --border:    #1c1c38;
    --text:      #d4d4f0;
    --muted:     #55557a;
    --accent:    #4a9eff;
    --gold:      #f0c040;
    --red:       #f97060;
    --green:     #50e0a0;
    --blue:      #60a8f9;
}

/* ── App shell ── */
html, body, .stApp {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'Syne', sans-serif !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* ── Headers ── */
h1, h2, h3 {
    font-family: 'Syne', sans-serif !important;
    color: var(--text) !important;
    letter-spacing: -0.02em;
}

/* ── Inputs ── */
.stTextInput input, .stTextArea textarea, .stNumberInput input {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 6px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(74,158,255,0.15) !important;
}

/* ── Buttons ── */
.stButton > button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    letter-spacing: 0.04em !important;
    padding: 0.5rem 1.4rem !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    background: #3a8ef0 !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 16px rgba(74,158,255,0.35) !important;
}

/* ── Selectbox / slider ── */
.stSelectbox > div > div,
.stSlider > div {
    background: var(--panel) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    font-family: 'Syne', sans-serif !important;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    padding: 12px 16px !important;
}
[data-testid="stMetricLabel"] { color: var(--muted) !important; font-size: 11px !important; letter-spacing: 0.08em; text-transform: uppercase; }
[data-testid="stMetricValue"] { color: var(--text) !important; font-family: 'JetBrains Mono', monospace !important; }
[data-testid="stMetricDelta"] { font-size: 11px !important; }

/* ── DataFrame / tables ── */
.stDataFrame { background: var(--panel) !important; border-radius: 8px !important; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--surface) !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    padding: 10px 20px !important;
    border-radius: 0 !important;
}
.stTabs [aria-selected="true"] {
    background: var(--panel) !important;
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}

/* ── Dividers ── */
hr { border-color: var(--border) !important; }

/* ── Status badges ── */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}
.badge-running  { background: rgba(74,158,255,0.15); color: #4a9eff; border: 1px solid rgba(74,158,255,0.3); }
.badge-complete { background: rgba(80,224,160,0.15); color: #50e0a0; border: 1px solid rgba(80,224,160,0.3); }
.badge-failed   { background: rgba(249,112, 96,0.15); color: #f97060; border: 1px solid rgba(249,112,96,0.3); }

/* ── Score bar ── */
.score-bar-wrap {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 16px 20px;
    margin: 4px 0;
}
.score-label {
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 6px;
}
.score-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    line-height: 1;
}
.score-track {
    height: 4px;
    background: var(--border);
    border-radius: 2px;
    margin-top: 10px;
    overflow: hidden;
}
.score-fill {
    height: 100%;
    border-radius: 2px;
    transition: width 0.5s ease;
}

/* ── Run card ── */
.run-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px 18px;
    margin-bottom: 8px;
    transition: border-color 0.15s;
}
.run-card:hover { border-color: var(--accent); }
.run-id {
    font-family: 'JetBrains Mono', monospace;
    font-size: 12px;
    color: var(--accent);
    margin-bottom: 4px;
}
.run-smiles {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: var(--muted);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

/* ── HTML viewer frame ── */
.html-frame-wrapper {
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    background: var(--panel);
}

/* ── Info box ── */
.info-box {
    background: rgba(74,158,255,0.08);
    border: 1px solid rgba(74,158,255,0.25);
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 13px;
    color: var(--text);
    margin: 8px 0;
}

/* ── Warning box ── */
.warn-box {
    background: rgba(240,192,64,0.08);
    border: 1px solid rgba(240,192,64,0.25);
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 13px;
    color: var(--text);
    margin: 8px 0;
}

/* ── Stage timeline ── */
.stage-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 0;
    border-bottom: 1px solid var(--border);
    font-size: 13px;
}
.stage-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

/* ── Logo area ── */
.logo-area {
    text-align: center;
    padding: 24px 0 16px;
}
.logo-hex {
    font-size: 38px;
    line-height: 1;
    color: var(--accent);
}
.logo-title {
    font-family: 'Syne', sans-serif;
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text);
    margin-top: 6px;
}
.logo-sub {
    font-size: 11px;
    color: var(--muted);
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-top: 2px;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────

def api_get(path: str, **params):
    """GET from FastAPI backend; returns (data, error_str)."""
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=10)
        if r.status_code == 200:
            return r.json(), None
        return None, f"HTTP {r.status_code}: {r.text[:200]}"
    except requests.ConnectionError:
        return None, "Cannot reach the FastAPI backend. Is it running on port 8000?"
    except Exception as e:
        return None, str(e)


def api_post(path: str, json_body: dict):
    """POST to FastAPI backend."""
    try:
        r = requests.post(f"{API_BASE}{path}", json=json_body, timeout=10)
        if r.status_code == 200:
            return r.json(), None
        return None, f"HTTP {r.status_code}: {r.text[:200]}"
    except requests.ConnectionError:
        return None, "Cannot reach the FastAPI backend. Is it running on port 8000?"
    except Exception as e:
        return None, str(e)


def score_color(score: float | None) -> str:
    if score is None:
        return "#55557a"
    if score >= 0.7:
        return "#50e0a0"
    if score >= 0.4:
        return "#f0c040"
    return "#f97060"


def status_badge(status: str) -> str:
    cls = {"running": "badge-running",
           "completed": "badge-complete",
           "failed": "badge-failed"}.get(status, "badge-running")
    return f'<span class="badge {cls}">{status}</span>'


def score_bar_html(label: str, value: float | None, color: str) -> str:
    pct = f"{(value or 0) * 100:.0f}%"
    val_str = f"{value:.4f}" if value is not None else "—"
    return f"""
    <div class="score-bar-wrap">
        <div class="score-label">{label}</div>
        <div class="score-value" style="color:{color}">{val_str}</div>
        <div class="score-track">
          <div class="score-fill" style="width:{pct};background:{color}"></div>
        </div>
    </div>"""


def get_html_output(run_id: str, file_key: str) -> str | None:
    """Fetch an HTML output file as raw text from the backend."""
    try:
        r = requests.get(f"{API_BASE}/runs/{run_id}/html/{file_key}", timeout=10)
        if r.status_code == 200:
            return r.text
        return None
    except Exception:
        return None


def render_html_viewer(html_content: str, height: int = 640):
    """Embed HTML content in a scrollable iframe."""
    import base64
    b64 = base64.b64encode(html_content.encode()).decode()
    st.markdown(
        f"""<div class="html-frame-wrapper">
        <iframe src="data:text/html;base64,{b64}"
                width="100%" height="{height}"
                style="border:none;display:block;"
                sandbox="allow-scripts allow-same-origin">
        </iframe></div>""",
        unsafe_allow_html=True,
    )


# ── Sidebar ───────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""
    <div class="logo-area">
        <div class="logo-hex">⬡</div>
        <div class="logo-title">XPharma</div>
        <div class="logo-sub">GNN Interpretability</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🔬  Run Pipeline", "📋  History", "🔍  Inspect Run", "🔎  Search by Score"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    # Backend health check
    health, err = api_get("/")
    if err:
        st.markdown(
            f'<div class="warn-box">⚠️ Backend offline<br><small style="color:#55557a">{err}</small></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="info-box">✅ Backend connected</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        '<div style="font-size:11px;color:#55557a;text-align:center;padding-top:4px;">'
        'FastAPI · MongoDB · chemprop<br>MCTS · KernelSHAP · RDKit'
        '</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════
# PAGE: Run Pipeline
# ═══════════════════════════════════════════════════════════════════

if page == "🔬  Run Pipeline":
    st.markdown("## Run Pipeline")
    st.markdown(
        '<div class="info-box">Submit a SMILES string to start the full 7-stage GNN interpretability pipeline. '
        'The run executes asynchronously — use <b>Inspect Run</b> to track progress and view outputs.</div>',
        unsafe_allow_html=True,
    )

    with st.form("pipeline_form"):
        smiles = st.text_area(
            "SMILES String",
            placeholder="e.g.  O=C(O)C[C@@H](O)C[C@@H](O)CCc1c(-c2ccc(F)cc2)c(F)c2cc(F)ccc2n1",
            height=80,
            help="Paste the SMILES notation of the molecule you want to analyse.",
        )

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            top_k = st.number_input("Top-K Fragments", min_value=5, max_value=30, value=15,
                                    help="Number of top fragments kept after Stage 2 screening.")
        with col2:
            n_rollouts = st.number_input("MCTS Rollouts", min_value=10, max_value=500, value=60,
                                         help="MCTS search depth for Stage 4.")
        with col3:
            n_shap = st.number_input("SHAP Samples", min_value=64, max_value=4096, value=512,
                                     help="KernelSHAP coalition samples for Stage 5.")
        with col4:
            use_greedy = st.selectbox("Search Mode", ["Greedy (fast)", "Full MCTS"],
                                      help="Greedy is faster; full MCTS is more thorough.")

        submitted = st.form_submit_button("▶  Start Pipeline", use_container_width=True)

    if submitted:
        if not smiles.strip():
            st.error("Please enter a SMILES string.")
        else:
            payload = {
                "smiles": smiles.strip(),
                "top_k": int(top_k),
                "n_rollouts": int(n_rollouts),
                "n_shap_samples": int(n_shap),
                "use_greedy": use_greedy == "Greedy (fast)",
            }
            with st.spinner("Submitting pipeline…"):
                result, err = api_post("/run-pipeline", payload)

            if err:
                st.error(f"Failed to start pipeline: {err}")
            else:
                run_id = result.get("run_id", "unknown")
                st.success(f"Pipeline started! Run ID: `{run_id}`")
                st.session_state["last_run_id"] = run_id
                st.markdown(
                    f'<div class="info-box">📌 Go to <b>Inspect Run</b> and enter '
                    f'<code>{run_id}</code> to monitor progress and view HTML outputs.</div>',
                    unsafe_allow_html=True,
                )

    # ── Example molecules
    st.markdown("---")
    st.markdown("#### Example Molecules")
    examples = {
        "Atorvastatin (BACE-1 scaffold)":
            "O=C(O)C[C@@H](O)C[C@@H](O)CCc1c(-c2ccc(F)cc2)c(F)c2cc(F)ccc2n1",
        "Ibuprofen":
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
        "Verubecestat (BACE-1 inhibitor)":
            "O=S(=O)(N)c1cc2c(cc1F)CC(C(=O)Nc1ccc(F)cc1F)(CS2)c1cncnc1",
    }
    for label, smi in examples.items():
        if st.button(f"Use: {label}", key=f"ex_{label}"):
            st.session_state["prefill_smiles"] = smi
            st.info(f"Copied to clipboard: `{smi}` — paste into the SMILES box above.")


# ═══════════════════════════════════════════════════════════════════
# PAGE: History
# ═══════════════════════════════════════════════════════════════════

elif page == "📋  History":
    st.markdown("## Run History")

    col_a, col_b = st.columns([3, 1])
    with col_b:
        limit = st.selectbox("Show last", [10, 20, 50, 100], index=1)
    with col_a:
        if st.button("⟳  Refresh"):
            st.rerun()

    runs, err = api_get("/runs", limit=limit)

    if err:
        st.error(err)
    elif not runs:
        st.markdown(
            '<div class="info-box">No runs found. Start a pipeline from the <b>Run Pipeline</b> page.</div>',
            unsafe_allow_html=True,
        )
    else:
        # Summary metrics
        total = len(runs)
        completed = sum(1 for r in runs if r.get("status") == "completed")
        running   = sum(1 for r in runs if r.get("status") == "running")
        failed    = sum(1 for r in runs if r.get("status") == "failed")
        avg_score = None
        scores = [r.get("bace1_score") for r in runs if r.get("bace1_score") is not None]
        if scores:
            avg_score = sum(scores) / len(scores)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Runs", total)
        m2.metric("Completed", completed)
        m3.metric("Running", running)
        m4.metric("Failed", failed)
        m5.metric("Avg BACE-1 Score", f"{avg_score:.3f}" if avg_score else "—")

        st.markdown("---")

        # Table
        import pandas as pd
        rows = []
        for r in runs:
            rows.append({
                "Run ID": r.get("run_id", ""),
                "Status": r.get("status", ""),
                "SMILES": (r.get("smiles") or "")[:50] + "…" if len(r.get("smiles") or "") > 50 else r.get("smiles", ""),
                "BACE-1 Score": round(r.get("bace1_score"), 4) if r.get("bace1_score") is not None else None,
                "Inhibitor?": "Yes" if r.get("is_inhibitor") else ("No" if r.get("is_inhibitor") is False else ""),
                "Validation": "✓" if r.get("validation_passed") else ("✗" if r.get("validation_passed") is False else ""),
                "Created": r.get("created_at", "")[:19] if r.get("created_at") else "",
            })
        df = pd.DataFrame(rows)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Run ID": st.column_config.TextColumn(width=200),
                "BACE-1 Score": st.column_config.ProgressColumn(
                    min_value=0.0, max_value=1.0, format="%.4f"
                ),
            },
        )

        # Quick-open shortcut
        st.markdown("---")
        st.markdown("**Quick-open a run** — click a Run ID below:")
        for r in runs[:10]:
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.code(r.get("run_id", ""), language=None)
            with col2:
                st.markdown(status_badge(r.get("status", "")), unsafe_allow_html=True)
            with col3:
                if r.get("bace1_score") is not None:
                    sc = r["bace1_score"]
                    st.markdown(
                        f'<span style="font-family:JetBrains Mono,monospace;font-size:13px;'
                        f'color:{score_color(sc)}">{sc:.4f}</span>',
                        unsafe_allow_html=True,
                    )


# ═══════════════════════════════════════════════════════════════════
# PAGE: Inspect Run
# ═══════════════════════════════════════════════════════════════════

elif page == "🔍  Inspect Run":
    st.markdown("## Inspect Run")

    # Pre-fill from "Run Pipeline" page if a run was just started
    default_run = st.session_state.get("last_run_id", "")
    run_id_input = st.text_input(
        "Run ID",
        value=default_run,
        placeholder="run_20240115_143022",
        help="Enter the run_id returned by the pipeline submission.",
    )

    col_load, col_auto = st.columns([2, 1])
    with col_load:
        load_btn = st.button("Load Run", use_container_width=True)
    with col_auto:
        auto_refresh = st.checkbox("Auto-refresh (5 s)", value=False)

    if auto_refresh and run_id_input:
        time.sleep(5)
        st.rerun()

    if load_btn or (auto_refresh and run_id_input):
        if not run_id_input.strip():
            st.error("Enter a Run ID first.")
        else:
            doc, err = api_get(f"/runs/{run_id_input.strip()}")

            if err:
                st.error(err)
            else:
                status = doc.get("status", "unknown")

                # ── Header row
                hc1, hc2, hc3 = st.columns([3, 1, 1])
                with hc1:
                    st.markdown(
                        f'<div class="run-id">{doc.get("run_id", "")}</div>'
                        f'<div class="run-smiles">{doc.get("smiles", "")}</div>',
                        unsafe_allow_html=True,
                    )
                with hc2:
                    st.markdown(status_badge(status), unsafe_allow_html=True)
                with hc3:
                    created = doc.get("created_at", "")[:19] if doc.get("created_at") else "—"
                    st.markdown(
                        f'<div style="font-size:11px;color:#55557a;font-family:JetBrains Mono,monospace">'
                        f'{created}</div>',
                        unsafe_allow_html=True,
                    )

                st.markdown("---")

                if status == "failed":
                    st.error(f"Pipeline failed: {doc.get('error', 'unknown error')}")

                elif status == "running":
                    st.markdown(
                        '<div class="info-box">⏳ Pipeline is running… Enable <b>Auto-refresh</b> to poll automatically.</div>',
                        unsafe_allow_html=True,
                    )
                    # Show whatever partial results exist
                    if doc.get("bace1_score") is not None:
                        st.markdown("**Partial results so far:**")
                        st.metric("BACE-1 Score (Stage 0)", f"{doc['bace1_score']:.4f}")

                else:
                    # ── Completed — show full results
                    tab_summary, tab_fragment, tab_shap, tab_stage7 = st.tabs([
                        "📊 Summary",
                        "🔗 Fragment Graph",
                        "🎯 SHAP Map",
                        "📈 Stage 7 Output",
                    ])

                    # ── Tab: Summary
                    with tab_summary:
                        sc1, sc2, sc3 = st.columns(3)
                        bace_score = doc.get("bace1_score")
                        mcts_score = doc.get("mcts_best_pred")
                        faith_grade = doc.get("faithfulness_grade", "—")
                        val_passed  = doc.get("validation_passed")

                        with sc1:
                            st.markdown(
                                score_bar_html("BACE-1 Score", bace_score, score_color(bace_score)),
                                unsafe_allow_html=True,
                            )
                        with sc2:
                            st.markdown(
                                score_bar_html("MCTS Best Pred", mcts_score, score_color(mcts_score)),
                                unsafe_allow_html=True,
                            )
                        with sc3:
                            val_color = "#50e0a0" if val_passed else "#f97060"
                            val_label = "PASSED" if val_passed else "FAILED"
                            st.markdown(
                                f"""<div class="score-bar-wrap">
                                  <div class="score-label">Validation</div>
                                  <div class="score-value" style="color:{val_color}">{val_label}</div>
                                  <div style="font-family:'JetBrains Mono',monospace;font-size:12px;
                                              color:#55557a;margin-top:6px">
                                      Faithfulness: {faith_grade}
                                  </div>
                                </div>""",
                                unsafe_allow_html=True,
                            )

                        st.markdown("---")

                        # Stage breakdown
                        st.markdown("#### Pipeline Stage Breakdown")
                        stages = [
                            ("0", "BACE-1 Prediction",
                             doc.get("bace1_score") is not None,
                             f"Score={bace_score:.4f}, Inhibitor={doc.get('is_inhibitor')}" if bace_score else ""),
                            ("1", "Fragment Generation",
                             doc.get("n_fragments") is not None,
                             f"{doc.get('n_fragments', '?')} fragments generated"),
                            ("2", "Perturbation Screening",
                             bool(doc.get("top_fragments")),
                             f"Top-{doc.get('top_k', '?')} fragments retained"),
                            ("3", "Fragment Graph",
                             bool(doc.get("html_files", {}).get("fragment_graph")),
                             "Interactive graph built"),
                            ("4", "MCTS Search",
                             doc.get("mcts_best_pred") is not None,
                             f"Best pred={mcts_score:.4f}" if mcts_score else ""),
                            ("5", "SHAP Attribution",
                             bool(doc.get("html_files", {}).get("shap_map")),
                             "KernelSHAP complete"),
                            ("6", "Validation",
                             doc.get("validation_passed") is not None,
                             f"Grade={faith_grade}, Passed={val_passed}"),
                            ("7", "Visualisation",
                             bool(doc.get("html_files", {}).get("stage7_output")),
                             "HTML outputs written"),
                        ]
                        for num, name, done, detail in stages:
                            dot_color = "#50e0a0" if done else "#55557a"
                            st.markdown(
                                f"""<div class="stage-row">
                                  <div class="stage-dot" style="background:{dot_color}"></div>
                                  <div style="font-family:'JetBrains Mono',monospace;font-size:12px;
                                              color:#55557a;width:28px">S{num}</div>
                                  <div style="font-weight:600;flex:1">{name}</div>
                                  <div style="font-size:12px;color:#55557a">{detail}</div>
                                </div>""",
                                unsafe_allow_html=True,
                            )

                        # Raw doc expander
                        with st.expander("Raw MongoDB Document"):
                            import json
                            # Remove internal ObjectId-like fields for display
                            safe_doc = {k: v for k, v in doc.items() if k != "_id"}
                            st.json(safe_doc)

                    # ── Tab: Fragment Graph
                    with tab_fragment:
                        st.markdown(
                            '<div class="info-box">Interactive fragment graph — click nodes to explore '
                            'structural subgraphs and their perturbation scores.</div>',
                            unsafe_allow_html=True,
                        )
                        html = get_html_output(run_id_input.strip(), "fragment_graph")
                        if html:
                            render_html_viewer(html, height=720)
                        else:
                            st.warning("Fragment graph HTML not yet available for this run.")

                    # ── Tab: SHAP Map
                    with tab_shap:
                        st.markdown(
                            '<div class="info-box">Atom-level SHAP importance map. '
                            '<b style="color:#f97060">Red</b> = promotes BACE-1 activity &nbsp;|&nbsp; '
                            '<b style="color:#60a8f9">Blue</b> = suppresses &nbsp;|&nbsp; '
                            '<b style="color:#888">Grey</b> = neutral.</div>',
                            unsafe_allow_html=True,
                        )
                        html = get_html_output(run_id_input.strip(), "shap_map")
                        if html:
                            render_html_viewer(html, height=580)
                        else:
                            st.warning("SHAP map HTML not yet available for this run.")

                    # ── Tab: Stage 7 Output
                    with tab_stage7:
                        st.markdown(
                            '<div class="info-box">Full Stage 7 composite visualisation — '
                            'combines SHAP attribution, MCTS trajectory, and validation metrics.</div>',
                            unsafe_allow_html=True,
                        )
                        html = get_html_output(run_id_input.strip(), "stage7_output")
                        if html:
                            render_html_viewer(html, height=900)
                        else:
                            st.warning("Stage 7 HTML not yet available for this run.")


# ═══════════════════════════════════════════════════════════════════
# PAGE: Search by Score
# ═══════════════════════════════════════════════════════════════════

elif page == "🔎  Search by Score":
    st.markdown("## Search by BACE-1 Score")
    st.markdown(
        '<div class="info-box">Filter completed runs by their predicted BACE-1 inhibition score.</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        min_score = st.slider("Minimum Score", 0.0, 1.0, 0.5, 0.01)
    with col2:
        max_score = st.slider("Maximum Score", 0.0, 1.0, 1.0, 0.01)
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        search_btn = st.button("Search", use_container_width=True)

    if search_btn:
        if min_score > max_score:
            st.error("Minimum score must be ≤ maximum score.")
        else:
            results, err = api_get("/search", min_score=min_score, max_score=max_score)
            if err:
                st.error(err)
            elif not results:
                st.info(f"No runs found with score in [{min_score:.2f}, {max_score:.2f}].")
            else:
                st.markdown(f"**{len(results)} run(s) found:**")

                import pandas as pd
                rows = []
                for r in results:
                    rows.append({
                        "Run ID": r.get("run_id", ""),
                        "SMILES": (r.get("smiles") or "")[:60] + "…" if len(r.get("smiles") or "") > 60 else r.get("smiles", ""),
                        "BACE-1 Score": r.get("bace1_score"),
                        "Inhibitor?": "Yes" if r.get("is_inhibitor") else "No",
                        "Validation": "✓ Passed" if r.get("validation_passed") else "✗ Failed",
                    })
                df = pd.DataFrame(rows)
                st.dataframe(
                    df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "BACE-1 Score": st.column_config.ProgressColumn(
                            min_value=0.0, max_value=1.0, format="%.4f"
                        ),
                    },
                )

                # Score distribution mini-chart
                scores = [r.get("bace1_score") for r in results if r.get("bace1_score") is not None]
                if len(scores) >= 3:
                    import pandas as pd
                    st.markdown("---")
                    st.markdown("**Score Distribution**")
                    hist_df = pd.DataFrame({"BACE-1 Score": scores})
                    st.bar_chart(hist_df["BACE-1 Score"].value_counts(bins=10).sort_index())