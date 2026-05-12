# database.py
# ─────────────────────────────────────────────────────────────────
# MongoDB connection and all database operations for XPharma.
# Import this module wherever you need to read/write pipeline results.
# ─────────────────────────────────────────────────────────────────

import os
import logging
from datetime import datetime
from typing import Optional, Dict, Any, List
from pymongo import MongoClient, DESCENDING
from pymongo.collection import Collection
from bson import ObjectId

log = logging.getLogger(__name__)

# ── Connection ────────────────────────────────────────────────────
# Change MONGO_URI if you move MongoDB to a cloud server later.
MONGO_URI = os.getenv('MONGO_URI', 'mongodb://localhost:27017')
DB_NAME   = 'xpharma_db'

_client: Optional[MongoClient] = None

def get_client() -> MongoClient:
    """Return a shared MongoClient (created once, reused)."""
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        # Test the connection immediately so you get a clear error if
        # MongoDB is not running.
        _client.admin.command('ping')
        log.info(f'Connected to MongoDB at {MONGO_URI}')
    return _client

def get_collection(name: str) -> Collection:
    """Return a collection from xpharma_db."""
    return get_client()[DB_NAME][name]

# ── Convenience accessors ──────────────────────────────────────────
def runs_col()       -> Collection: return get_collection('pipeline_runs')
def fragments_col()  -> Collection: return get_collection('fragments')
def validation_col() -> Collection: return get_collection('validation_results')

# ── Run ID generator ───────────────────────────────────────────────
def make_run_id() -> str:
    """Generate a human-readable unique run ID based on timestamp."""
    return 'run_' + datetime.utcnow().strftime('%Y%m%d_%H%M%S')

# ── Create ─────────────────────────────────────────────────────────
def create_run(smiles: str, model_path: str, top_k: int = 15) -> str:
    """
    Insert a new pipeline run document with status='running'.
    Returns the run_id string so you can update it later.
    """
    run_id = make_run_id()
    doc = {
        'run_id':     run_id,
        'created_at': datetime.utcnow(),
        'status':     'running',
        'smiles':     smiles,
        'model_path': os.path.basename(model_path),
        'top_k':      top_k,
    }
    runs_col().insert_one(doc)
    log.info(f'Created run {run_id}')
    return run_id

# ── Update helpers ─────────────────────────────────────────────────
def update_run(run_id: str, fields: Dict[str, Any]) -> None:
    """
    Merge `fields` into an existing run document.
    Call this after each pipeline stage to save its output.
    """
    runs_col().update_one(
        {'run_id': run_id},
        {'$set': fields}
    )

def mark_run_complete(run_id: str) -> None:
    update_run(run_id, {'status': 'completed',
                        'completed_at': datetime.utcnow()})

def mark_run_failed(run_id: str, error: str) -> None:
    update_run(run_id, {'status': 'failed', 'error': error,
                        'failed_at': datetime.utcnow()})

# ── Save stage outputs ─────────────────────────────────────────────
def save_stage1(run_id: str, pool) -> None:
    """Save Stage 1 (fragment generation) results."""
    update_run(run_id, {
        'n_fragments':    len(pool.fragments),
        'fragment_smiles': [f.smiles for f in pool.fragments],
        'method_counts':   pool.method_counts,
    })

def save_stage2(run_id: str, screened) -> None:
    """Save Stage 2 (perturbation screening) results."""
    top_frags = []
    for frag in screened.top_fragments:
        score = screened.scores.get(frag.smiles)
        top_frags.append({
            'smiles':    frag.smiles,
            'delta':     round(score.delta, 4) if score else 0.0,
            'abs_delta': round(abs(score.delta), 4) if score else 0.0,
            'tier':      score.ablation_tier if score else 'unknown',
            'sources':   list(frag.source),
        })
    update_run(run_id, {
        'original_pred': round(screened.original_pred, 4),
        'top_fragments': top_frags,
    })

def save_stage4(run_id: str, result) -> None:
    """Save Stage 4 (MCTS) results."""
    update_run(run_id, {
        'mcts_best_smiles':  result.best_smiles,
        'mcts_best_pred':    round(result.best_pred, 4),
        'mcts_reward':       round(result.best_reward, 4),
        'mcts_scaffold_pred': round(result.scaffold_pred, 4),
        'mcts_fragments':    sorted(result.best_state),
        'mcts_n_rollouts':   result.n_rollouts,
        'mcts_elapsed_s':    round(result.elapsed_seconds, 1),
    })

def save_stage5(run_id: str, shap_result) -> None:
    """Save Stage 5 (SHAP) results."""
    # Convert int keys to strings (MongoDB requires string keys)
    shap_vals = {str(k): round(v, 6)
                 for k, v in shap_result.atom_shap_values.items()}
    bond_vals = {str(k): round(v, 6)
                 for k, v in shap_result.bond_shap_values.items()}
    update_run(run_id, {
        'shap_atom_values':   shap_vals,
        'shap_bond_values':   bond_vals,
        'shap_fragment_shap': {k: round(v, 6)
            for k, v in shap_result.fragment_shap.items()},
        'shap_baseline_pred': round(shap_result.baseline_pred, 4),
        'shap_full_pred':     round(shap_result.full_pred, 4),
        'shap_n_samples':     shap_result.n_samples,
    })

def save_stage6(run_id: str, vr) -> None:
    """Save Stage 6 (Validation) results."""
    update_run(run_id, {
        'validation_passed':      vr.passed,
        'faithfulness_gap':       round(vr.faithfulness_gap, 4),
        'faithfulness_grade':     vr.faithfulness_grade,
        'faithfulness_ok':        vr.faithfulness_ok,
        'stability_score':        round(vr.stability_score, 4),
        'pharmacophore_ok':       vr.pharmacophore_ok,
        'pharmacophore_hits':     {k: v for k, v
            in vr.pharmacophore_hits.items() if v},
    })

def save_html_paths(run_id: str, output_dir: str) -> None:
    """Save the output HTML file paths."""
    update_run(run_id, {
        'html_files': {
            'fragment_graph': str(output_dir + '/fragment_graph.html'),
            'stage7_output':  str(output_dir + '/stage7_output.html'),
            'shap_map':       str(output_dir + '/shap_map.html'),
        }
    })

# ── Read ────────────────────────────────────────────────────────────
def get_run(run_id: str) -> Optional[Dict]:
    """Fetch one run by its run_id. Returns None if not found."""
    doc = runs_col().find_one({'run_id': run_id})
    if doc:
        doc['_id'] = str(doc['_id'])   # make JSON-serializable
    return doc

def list_runs(limit: int = 20) -> List[Dict]:
    """
    Return the most recent `limit` runs, newest first.
    Returns only summary fields (not full SHAP atom dicts) for speed.
    """
    cursor = runs_col().find(
        {},   # no filter = all documents
        {     # projection: fields to include (1=include, 0=exclude)
            'run_id': 1, 'created_at': 1, 'status': 1,
            'smiles': 1, 'bace1_score': 1, 'is_inhibitor': 1,
            'mcts_best_pred': 1, 'faithfulness_grade': 1,
            'validation_passed': 1,
        }
    ).sort('created_at', DESCENDING).limit(limit)

    results = []
    for doc in cursor:
        doc['_id'] = str(doc['_id'])
        results.append(doc)
    return results

def search_runs_by_score(min_score: float, max_score: float = 1.0) -> List[Dict]:
    """Find all runs where the BACE-1 score is in [min_score, max_score]."""
    cursor = runs_col().find(
        {'bace1_score': {'$gte': min_score, '$lte': max_score}},
        {
            'run_id': 1, 'smiles': 1, 'bace1_score': 1, 'created_at': 1,
            'is_inhibitor': 1, 'validation_passed': 1,
        }
    ).sort('bace1_score', DESCENDING)
    return [{**doc, '_id': str(doc['_id'])} for doc in cursor]