from pydantic import BaseModel, Field
from typing import Optional, Dict, List
from datetime import datetime

# ── What the user sends to /run-pipeline ─────────────────────────
class RunRequest(BaseModel):
    smiles: str = Field(
        description='SMILES string of the molecule to analyse',
        example='O=C(O)C[C@@H](O)C[C@@H](O)CCc1c(-c2ccc(F)cc2)...'
    )
    top_k: int = Field(default=15, ge=5, le=30,
        description='Number of top fragments to keep after Stage 2')
    n_rollouts: int = Field(default=60, ge=10, le=500,
        description='MCTS rollouts for Stage 4')
    n_shap_samples: int = Field(default=512, ge=64, le=4096,
        description='KernelSHAP coalitions for Stage 5')
    use_greedy: bool = Field(default=True,
        description='Use greedy search instead of full MCTS (faster)')

# ── What /run-pipeline returns immediately ────────────────────────
class RunStarted(BaseModel):
    run_id: str
    message: str = 'Pipeline started. Poll /runs/{run_id} for status.'
    status: str = 'running'

# ── What /runs/{run_id} returns ───────────────────────────────────
class RunSummary(BaseModel):
    run_id: str
    status: str
    smiles: str
    created_at: Optional[datetime]
    bace1_score: Optional[float]
    is_inhibitor: Optional[bool]
    mcts_best_pred: Optional[float]
    faithfulness_grade: Optional[str]
    validation_passed: Optional[bool]
    error: Optional[str]

# ── What /runs returns (list) ─────────────────────────────────────
class RunListItem(BaseModel):
    run_id: str
    status: str
    smiles: str
    bace1_score: Optional[float]
    validation_passed: Optional[bool]
    created_at: Optional[datetime]
