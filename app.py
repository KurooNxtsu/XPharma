# app.py
# ─────────────────────────────────────────────────────────────────
# FastAPI server for the XPharma GNN interpretability pipeline.
# Exposes HTTP endpoints to trigger pipeline runs and query results.
# ─────────────────────────────────────────────────────────────────

import logging
import os
import sys
import traceback
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse

# Import your existing pipeline functions from stage1.py
# (they are all in the same file, so we import from it directly)
from stage1 import (
    load_chemprop_model, predict_bace1_inhibitor,
    generate_fragments, screen_fragments,
    build_fragment_graph, draw_fragment_graph_interactive,
    run_mcts, compute_shap, run_validation, visualize_shap,
    MODEL_PATH, OUTPUT_DIR, TOP_K, N_ROLLOUTS, SEED,
)
from database import (
    create_run, update_run, mark_run_complete, mark_run_failed,
    save_stage1, save_stage2, save_stage4, save_stage5, save_stage6,
    save_html_paths, get_run, list_runs, search_runs_by_score,
    get_client,
)
from schemas import RunRequest, RunStarted, RunSummary, RunListItem

logging.basicConfig(level=logging.INFO,
                    format='%(levelname)s | %(name)s | %(message)s')
log = logging.getLogger(__name__)

# Suppress /v1/models polling from AI dev tools (Cursor, Continue, Ollama, etc.)
# They probe this endpoint every few seconds looking for a local LLM server.
# The 404 is correct but the log spam is useless noise.
class _SuppressModelProbe(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return 'GET /v1/models' not in record.getMessage()

logging.getLogger('uvicorn.access').addFilter(_SuppressModelProbe())

# ── Load model once at startup (NOT per request) ──────────────────
# Loading the model takes ~1-2 seconds. Doing it once on startup
# means every API call is fast. If the model fails to load, the
# server won't start — you'll see the error immediately.
_MODEL = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _MODEL
    log.info('Loading chemprop model...')
    _MODEL = load_chemprop_model(MODEL_PATH)
    log.info('Model loaded. Testing MongoDB connection...')
    get_client()   # will raise if MongoDB is not running
    log.info('All systems ready.')
    yield
    log.info('Server shutting down.')

app = FastAPI(
    title='XPharma GNN Pipeline API',
    description='BACE-1 inhibitor GNN interpretability pipeline',
    version='1.0.0',
    lifespan=lifespan,
)

# ═══════════════════════════════════════════════════════════════════
# CORE PIPELINE RUNNER
# (this is the function that runs in the background)
# ═══════════════════════════════════════════════════════════════════

def _run_pipeline_task(run_id: str, req: RunRequest):
    """
    Execute the full 7-stage pipeline and save results to MongoDB.
    This runs in a background thread so the API returns immediately.
    """
    try:
        log.info(f'[{run_id}] Pipeline started for {req.smiles[:50]}...')

        # Stage 0 — Raw prediction
        # BUGFIX: pass _MODEL (already loaded at startup) instead of MODEL_PATH
        # so we don't reload from disk on every request (which also avoids
        # path issues on non-Windows machines with the hardcoded Windows path).
        from stage1 import _chemprop_predict_batch
        _raw_scores = _chemprop_predict_batch([req.smiles], _MODEL)
        _score = _raw_scores.get(req.smiles)
        if _score is None:
            raise RuntimeError(f"Model returned no prediction for: {req.smiles}")
        _is_inhibitor = bool(_score >= 0.5)
        _confidence   = "high" if abs(_score - 0.5) > 0.2 else "low"
        update_run(run_id, {
            'bace1_score':   round(_score, 4),
            'is_inhibitor':  _is_inhibitor,
            'confidence':    _confidence,
        })
        log.info(f'[{run_id}] Stage 0 done. Score={_score:.4f}')

        # Stage 1 — Fragment generation
        pool = generate_fragments(req.smiles, verbose=False)
        save_stage1(run_id, pool)
        log.info(f'[{run_id}] Stage 1 done. {len(pool.fragments)} fragments.')

        # Stage 2 — Perturbation screening
        screened = screen_fragments(
            pool, _MODEL, top_k=req.top_k, verbose=False
        )
        save_stage2(run_id, screened)
        log.info(f'[{run_id}] Stage 2 done.')

        # Stage 3 + 4 — Fragment graph & MCTS
        fg = build_fragment_graph(screened, verbose=False)
        draw_fragment_graph_interactive(
            fg, output_path=os.path.join(OUTPUT_DIR,'fragment_graph.html')
        )
        result = run_mcts(
            fg, _MODEL,
            cache=screened.cache,
            n_rollouts=req.n_rollouts,
            seed=SEED,
            verbose=False,
            use_greedy=req.use_greedy,
        )
        save_stage4(run_id, result)
        log.info(f'[{run_id}] Stage 4 done. Best pred={result.best_pred:.4f}')

        # Stage 5 — SHAP
        shap_result = compute_shap(
            result=result, screened=screened, fg=fg,
            model=_MODEL, cache=result.cache,
            n_samples=req.n_shap_samples,
            seed=SEED, verbose=False,
        )
        save_stage5(run_id, shap_result)
        log.info(f'[{run_id}] Stage 5 done.')

        # Stage 6 — Validation
        vr = run_validation(
            result=result, shap_result=shap_result,
            screened=screened, fg=fg, model=_MODEL,
            run_stability=False,   # skip slow re-runs via API
        )
        save_stage6(run_id, vr)
        log.info(f'[{run_id}] Stage 6 done. Passed={vr.passed}')

        # Stage 7 — Visualization
        viz_result = visualize_shap(
            shap_result=shap_result, result=result,
            validation_result=vr, screened=screened, fg=fg,
            display_inline=True,
        )
        # BUGFIX: visualize_shap() only saves stage7_output.html internally.
        # shap_map.html is only written in main() (CLI path), never in the API
        # path — so save_html_paths() was registering a file that didn't exist.
        # We now write it explicitly here from the returned shap_svg.
        shap_map_path = os.path.join(OUTPUT_DIR, 'shap_map.html')
        shap_html = (
            "<!DOCTYPE html><html>"
            "<head><meta charset='UTF-8'></head>"
            "<body style='background:#111;margin:0;padding:16px'>"
            + viz_result.get('shap_svg', '<p style="color:#aaa">No SHAP SVG generated.</p>')
            + "</body></html>"
        )
        with open(shap_map_path, 'w', encoding='utf-8') as _f:
            _f.write(shap_html)
        save_html_paths(run_id, OUTPUT_DIR)
        log.info(f'[{run_id}] Stage 7 done. HTML saved (including shap_map.html).')

        mark_run_complete(run_id)
        log.info(f'[{run_id}] Pipeline COMPLETE.')

    except Exception as exc:
        err_msg = traceback.format_exc()
        log.error(f'[{run_id}] Pipeline FAILED: {exc}')
        mark_run_failed(run_id, str(exc))

# ═══════════════════════════════════════════════════════════════════
# API ENDPOINTS
# ═══════════════════════════════════════════════════════════════════

@app.get('/v1/models', tags=['Compat'], include_in_schema=False)
def openai_models_stub():
    """
    Stub for OpenAI-compatible /v1/models endpoint.
    AI dev tools (Cursor, Continue, Ollama clients) probe this URL to
    discover local LLM servers. Returning an empty list stops the 404
    spam and any retry-on-error behaviour from those tools.
    """
    return {'object': 'list', 'data': []}


@app.get('/', tags=['Health'])
def health_check():
    """Quick check that the server is running."""
    return {'status': 'ok', 'service': 'XPharma Pipeline API'}


@app.post('/run-pipeline', response_model=RunStarted, tags=['Pipeline'])
def run_pipeline(
    req: RunRequest,
    background_tasks: BackgroundTasks,
):
    """
    Start the full 7-stage pipeline for a given SMILES string.
    The pipeline runs in the background — this endpoint returns
    immediately with a run_id. Poll /runs/{run_id} for status.
    """
    run_id = create_run(req.smiles, MODEL_PATH, req.top_k)
    background_tasks.add_task(_run_pipeline_task, run_id, req)
    return RunStarted(run_id=run_id)


@app.get('/runs/{run_id}', tags=['Results'])
def get_run_by_id(run_id: str):
    """
    Get the full result document for one run.
    status will be 'running', 'completed', or 'failed'.
    """
    doc = get_run(run_id)
    if doc is None:
        raise HTTPException(status_code=404,
                            detail=f'Run {run_id} not found')
    return doc


@app.get('/runs', tags=['Results'])
def list_recent_runs(limit: int = 20):
    """List the most recent pipeline runs (summary only)."""
    return list_runs(limit=limit)


@app.get('/runs/{run_id}/html/{file_key}',
         response_class=HTMLResponse, tags=['Results'])
def get_html_output(run_id: str, file_key: str):
    """
    Serve an HTML output file directly in the browser.
    file_key: 'fragment_graph' | 'stage7_output' | 'shap_map'
    Example: GET /runs/run_20240115_143022/html/stage7_output
    """
    doc = get_run(run_id)
    if not doc:
        raise HTTPException(status_code=404, detail='Run not found')
    paths = doc.get('html_files', {})
    path  = paths.get(file_key)
    if not path or not os.path.exists(path):
        raise HTTPException(status_code=404, detail='HTML file not found')
    with open(path, encoding='utf-8') as f:
        return f.read()


@app.get('/search', tags=['Results'])
def search_by_score(min_score: float = 0.5, max_score: float = 1.0):
    """Find runs where BACE-1 score is in [min_score, max_score]."""
    return search_runs_by_score(min_score, max_score)