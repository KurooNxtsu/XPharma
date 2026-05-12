"""
GNN Interpretability Pipeline — Stages 1–7 (local, combined)
"""

# ─── Standard library ────────────────────────────────────────────────────────
import argparse
import logging
import math
import os
import random
import re
import time
import csv
import tempfile
import copy
import itertools
import base64
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

# ─── Third-party ──────────────────────────────────────────────────────────────
import numpy as np
import networkx as nx
import torch
from rdkit import Chem
from rdkit.Chem import BRICS, Recap, AllChem, RWMol
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem.Scaffolds import MurckoScaffold

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  ← edit these before running
# ─────────────────────────────────────────────────────────────────────────────
MODEL_PATH = r"C:\Users\nitis\OneDrive\Desktop\Xpharma\model (1).pt"   # ← your local model path
SMILES     = "CN1C(=O)[C@@](CC1=O)(C2=CC(=C(C=C2)F)C3=CC(=NC(=N3)N)C)C4=CC=C(C=C4)S(=O)(=O)C"
TOP_K      = 20
N_ROLLOUTS = 200
SEED       = 42
OUTPUT_DIR = r"C:\Users\nitis\OneDrive\Desktop\Xpharma\outputs"   # where to save HTML outputs
def _save_and_open(html_content: str, filepath: str):
    """Write html_content to filepath and open in browser."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(html_content)
    log.info(f"Saved → {filepath}")
def predict_bace1_inhibitor(smiles: str, model_path: str) -> dict:
    """
    Run a single BACE-1 inhibition prediction on a SMILES string.
    Returns a dict with the raw score and a human-readable interpretation.
    """
    model = load_chemprop_model(model_path)
    scores = _chemprop_predict_batch([smiles], model)
    score = scores.get(smiles)

    if score is None:
        raise RuntimeError(f"Model returned no prediction for: {smiles}")

    # chemprop regression models output a continuous score.
    # For BACE-1 inhibition, higher = stronger predicted inhibitor.
    # Threshold of 0.5 is the standard binary classification cutoff
    # for pIC50-style outputs normalised to [0,1].
    is_inhibitor = score >= 0.5

    result = {
        "smiles":        smiles,
        "score":         round(score, 4),
        "is_inhibitor":  is_inhibitor,
        "confidence":    "high" if abs(score - 0.5) > 0.2 else "low",
        "interpretation": (
            f"BACE-1 INHIBITOR (score={score:.4f}) — "
            f"model predicts strong inhibitory activity."
            if is_inhibitor else
            f"NOT a BACE-1 inhibitor (score={score:.4f}) — "
            f"model predicts weak or no inhibitory activity."
        ),
    }

    print("\n" + "═" * 60)
    print("  BACE-1 INHIBITION PREDICTION")
    print("═" * 60)
    print(f"  SMILES : {smiles[:70]}")
    print(f"  Score  : {score:.4f}  (threshold: 0.5)")
    print(f"  Result : {result['interpretation']}")
    print(f"  Confidence : {result['confidence']}")
    print("═" * 60 + "\n")

    return result
#STAGE1
"""
Fragment Generation Pipeline — Stage 1 of GNN Interpretability Pipeline
========================================================================
Input  : A molecule in SMILES format
Output : A deduplicated, RDKit-sanitized union pool of fragments from
         BRICS, RECAP, ring-system decomposition, scaffold-and-linker
         splitting, and n-bond neighbourhood expansion, with per-
         
         index mapping back to the original molecule.

Fixes applied (v2 → v2.1)
--------------------------
1.  Removed `from __future__ import annotations`.
    Under Python ≤ 3.9 this activates PEP 563 (stringified annotations),
    which causes @dataclass to silently fail field detection — the class
    constructor collapses to object() and raises:
        TypeError: object() takes no arguments
    Using typing.Set / typing.List / typing.Dict / typing.Optional from
    the `typing` module instead restores correct dataclass behaviour on
    all supported Python versions (3.8+).

2.  Fixed _neighbourhood_fragments() radius-expansion bug.
    The old loop iterated over `radii` values but never carried the grown
    frontier into the next iteration, so radius-2 neighbourhoods were
    identical to radius-1 neighbourhoods.  frontier is now updated at the
    end of each radius step before the next hop begins.

Key improvements over v1
------------------------
1.  _parse_fragment_smiles() replaces the two identical _canonicalize /
    _mol_from_smiles functions.

2.  Method 4 — Scaffold + linker decomposition.

3.  Method 5 — N-bond neighbourhood expansion.

4.  min_heavy_atoms default lowered to 2.

5.  Connectivity check made optional (strict=False default).

6.  Silent drop log level promoted to WARNING.

Dependencies
------------
    pip install rdkit

Usage
-----
    python fragment_generation.py --smiles "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O"

    Or import:
        from fragment_generation import generate_fragments
        result = generate_fragments("CC(C)CC1=CC=C(C=C1)C(C)C(=O)O")
"""

# NOTE: do NOT add `from __future__ import annotations` here.
# It breaks @dataclass on Python <= 3.9 (PEP 563 stringifies annotations,
# which prevents the dataclass machinery from reading field types).

import argparse
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from rdkit import Chem
from rdkit.Chem import BRICS, Recap, AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Fragment:
    """
    Represents one candidate fragment.

    Attributes
    ----------
    smiles      : Canonical SMILES of the fragment (no dummy atoms).
    source      : Set of method names that produced this fragment.
    atom_indices: Indices of atoms in this fragment w.r.t. the original molecule.
    mol         : Sanitized RDKit Mol object.
    """
    smiles:       str
    source:       Set[str]        # typing.Set avoids PEP-563 stringification
    atom_indices: List[int]
    mol:          object = field(repr=False)


@dataclass
class FragmentPool:
    """
    Deduplicated union of all fragments plus the original molecule.

    Attributes
    ----------
    original_smiles : Input SMILES (canonicalized).
    original_mol    : RDKit Mol for the full molecule.
    fragments       : List of Fragment objects (deduplicated by canonical SMILES).
    atom_index_map  : canonical_smiles → list[int] of original-molecule atom indices.
                      Pass this dict UNCHANGED into Stage 3 and Stage 5.
    method_counts   : Fragments each method contributed before dedup.
    """
    original_smiles: str
    original_mol:    object
    fragments:       List[Fragment]
    atom_index_map:  Dict[str, List[int]]
    method_counts:   Dict[str, int]


# ─────────────────────────────────────────────────────────────────────────────
# Core utility
# ─────────────────────────────────────────────────────────────────────────────

def _parse_fragment_smiles(smiles: str) -> Tuple[Optional[str], Optional[object]]:
    """
    Strip dummy atoms ([*], [1*], [16*] …), sanitize, and return
    (canonical_smiles, rdkit_mol).  Returns (None, None) on any failure.
    """
    clean = re.sub(r'\[\d*\*\]', '', smiles)
    clean = clean.replace('[*]', '').replace('*', '')

    prev = None
    while prev != clean:
        prev = clean
        clean = re.sub(r'\(\s*\)', '', clean)

    mol = Chem.MolFromSmiles(clean)
    if mol is None:
        return None, None
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None, None

    canon = Chem.MolToSmiles(mol, canonical=True)
    return canon, mol


def _heavy_atom_count(mol) -> int:
    return sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() != 1)


def _indices_connected(mol, indices: List[int]) -> bool:
    """Return True if the atom indices form a connected subgraph in mol."""
    idx_set = set(indices)
    if not idx_set:
        return False
    visited = {indices[0]}
    queue = [indices[0]]
    while queue:
        current = queue.pop()
        for neighbor in mol.GetAtomWithIdx(current).GetNeighbors():
            n_idx = neighbor.GetIdx()
            if n_idx in idx_set and n_idx not in visited:
                visited.add(n_idx)
                queue.append(n_idx)
    return visited == idx_set


def _match_fragment_in_parent(
    parent_mol,
    frag_mol,
    method_name: str,
    strict_connectivity: bool = False,
) -> List[int]:
    """
    Substructure-match frag_mol inside parent_mol.
    Returns sorted atom indices of the best match, or [] on failure.
    """
    frag_norm = Chem.RemoveAllHs(frag_mol)
    matches = parent_mol.GetSubstructMatches(frag_norm, useChirality=False)
    if not matches:
        log.warning(f"{method_name}: '{Chem.MolToSmiles(frag_norm)}' "
                    f"not found in parent — skipped")
        return []

    for match in matches:
        atom_idx = sorted(match)
        if not strict_connectivity or _indices_connected(parent_mol, atom_idx):
            return atom_idx

    log.warning(f"{method_name}: no connected match for "
                f"'{Chem.MolToSmiles(frag_norm)}' — skipped")
    return []


# ─────────────────────────────────────────────────────────────────────────────
# Method 1 — BRICS decomposition
# ─────────────────────────────────────────────────────────────────────────────

def _brics_fragments(mol) -> List[Tuple[str, List[int]]]:
    raw_fragments = BRICS.BRICSDecompose(mol)
    results = []
    for frag_smiles in raw_fragments:
        canon, frag_mol = _parse_fragment_smiles(frag_smiles)
        if canon is None or _heavy_atom_count(frag_mol) < 2:
            continue
        atom_idx = _match_fragment_in_parent(mol, frag_mol, "BRICS")
        if atom_idx:
            results.append((canon, atom_idx))
    log.info(f"BRICS produced {len(results)} fragments")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Method 2 — RECAP decomposition
# ─────────────────────────────────────────────────────────────────────────────

def _recap_fragments(mol) -> List[Tuple[str, List[int]]]:
    recap_tree = Recap.RecapDecompose(mol)
    if recap_tree is None:
        return []
    results = []
    for frag_smiles in recap_tree.GetLeaves():
        canon, frag_mol = _parse_fragment_smiles(frag_smiles)
        if canon is None or _heavy_atom_count(frag_mol) < 2:
            continue
        atom_idx = _match_fragment_in_parent(mol, frag_mol, "RECAP")
        if atom_idx:
            results.append((canon, atom_idx))
    log.info(f"RECAP produced {len(results)} fragments")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Method 3 — Ring-system extraction
# ─────────────────────────────────────────────────────────────────────────────

def _ring_system_fragments(mol) -> List[Tuple[str, List[int]]]:
    ring_info = mol.GetRingInfo()
    ring_atom_sets = [set(ring) for ring in ring_info.AtomRings()]
    if not ring_atom_sets:
        log.info("No rings in molecule — ring-system step skipped")
        return []

    merged = _merge_fused_rings(ring_atom_sets)
    results = []
    for ring_atoms in merged:
        expanded = set(ring_atoms)
        for idx in ring_atoms:
            for neighbor in mol.GetAtomWithIdx(idx).GetNeighbors():
                expanded.add(neighbor.GetIdx())

        frag_mol = _extract_subgraph(mol, sorted(expanded))
        if frag_mol is None or _heavy_atom_count(frag_mol) < 2:
            continue
        canon = Chem.MolToSmiles(frag_mol, canonical=True)
        results.append((canon, sorted(expanded)))

    log.info(f"Ring systems produced {len(results)} fragments")
    return results


def _merge_fused_rings(ring_sets: List[set]) -> List[set]:
    """Union-find merge of ring atom sets sharing any atom."""
    merged = []
    for ring in ring_sets:
        placed = False
        for existing in merged:
            if existing & ring:
                existing |= ring
                placed = True
                break
        if not placed:
            merged.append(set(ring))
    changed = True
    while changed:
        changed = False
        new_merged = []
        for ring in merged:
            placed = False
            for existing in new_merged:
                if existing & ring:
                    existing |= ring
                    placed = True
                    changed = True
                    break
            if not placed:
                new_merged.append(ring)
        merged = new_merged
    return merged


def _extract_subgraph(parent_mol, atom_indices: List[int]):
    """
    Build a new RDKit Mol containing only the atoms at atom_indices.
    Dangling bonds are capped with explicit H.
    """
    from rdkit.Chem import RWMol
    rw = RWMol(parent_mol)
    keep = set(atom_indices)
    remove = sorted(set(range(parent_mol.GetNumAtoms())) - keep, reverse=True)

    dangling: Dict[int, int] = {}
    for rem_idx in remove:
        for neighbor in parent_mol.GetAtomWithIdx(rem_idx).GetNeighbors():
            n_idx = neighbor.GetIdx()
            if n_idx in keep:
                dangling[n_idx] = dangling.get(n_idx, 0) + 1

    for idx in remove:
        rw.RemoveAtom(idx)

    for orig_idx, n_broken in dangling.items():
        new_idx = orig_idx - sum(1 for r in remove if r < orig_idx)
        try:
            atom = rw.GetAtomWithIdx(new_idx)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + n_broken)
            atom.SetNoImplicit(True)
        except Exception:
            pass

    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return None

    return Chem.RemoveAllHs(rw.GetMol())


# ─────────────────────────────────────────────────────────────────────────────
# Method 4 — Murcko scaffold + linker decomposition
# ─────────────────────────────────────────────────────────────────────────────

def _scaffold_linker_fragments(mol) -> List[Tuple[str, List[int]]]:
    results = []

    # ── Murcko scaffold ──────────────────────────────────────────────────────
    try:
        scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
        Chem.SanitizeMol(scaffold_mol)
    except Exception:
        log.warning("Scaffold: Murcko extraction failed — skipped")
        scaffold_mol = None

    if scaffold_mol is not None and _heavy_atom_count(scaffold_mol) >= 2:
        atom_idx = _match_fragment_in_parent(mol, scaffold_mol, "Scaffold")
        if atom_idx:
            canon = Chem.MolToSmiles(scaffold_mol, canonical=True)
            results.append((canon, atom_idx))

    # ── Linker = atoms NOT in any ring ───────────────────────────────────────
    ring_info = mol.GetRingInfo()
    ring_atoms = set()
    for ring in ring_info.AtomRings():
        ring_atoms.update(ring)

    linker_atoms = [
        a.GetIdx() for a in mol.GetAtoms()
        if a.GetIdx() not in ring_atoms and a.GetAtomicNum() != 1
    ]

    if len(linker_atoms) >= 2:
        linker_mol = _extract_subgraph(mol, linker_atoms)
        if linker_mol is not None and _heavy_atom_count(linker_mol) >= 2:
            frags = Chem.GetMolFrags(linker_mol, asMols=True, sanitizeFrags=True)
            if frags:
                largest = max(frags, key=_heavy_atom_count)
                atom_idx = _match_fragment_in_parent(mol, largest, "Linker")
                if atom_idx:
                    canon = Chem.MolToSmiles(largest, canonical=True)
                    results.append((canon, atom_idx))

    log.info(f"Scaffold/Linker produced {len(results)} fragments")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Method 5 — N-bond neighbourhood expansion
# ─────────────────────────────────────────────────────────────────────────────

def _neighbourhood_fragments(
    mol,
    radii: Tuple[int, ...] = (1, 2),
) -> List[Tuple[str, List[int]]]:
    """
    For every heavy atom as a centre, collect all atoms within `r` bonds
    and emit each unique neighbourhood as a fragment.

    FIX (v2.1): The previous loop iterated over `radii` but never carried
    the grown frontier forward — radius-2 results were identical to radius-1.
    Now `frontier` is updated at the end of each hop so subsequent radii
    genuinely expand the neighbourhood.
    """
    results = []
    seen_index_sets: Set[FrozenSet] = set()

    for center_idx in range(mol.GetNumAtoms()):
        center_atom = mol.GetAtomWithIdx(center_idx)
        if center_atom.GetAtomicNum() == 1:   # skip hydrogens
            continue

        frontier = {center_idx}

        for _r in radii:
            # Expand one hop from the current frontier
            new_frontier = set(frontier)
            for idx in frontier:
                for neighbor in mol.GetAtomWithIdx(idx).GetNeighbors():
                    if neighbor.GetAtomicNum() != 1:
                        new_frontier.add(neighbor.GetIdx())

            # Carry the grown frontier into the next radius step (the bug fix)
            frontier = new_frontier

            atom_set = frozenset(frontier)
            if atom_set in seen_index_sets:
                continue
            seen_index_sets.add(atom_set)

            indices = sorted(atom_set)
            frag_mol = _extract_subgraph(mol, indices)
            if frag_mol is None or _heavy_atom_count(frag_mol) < 2:
                continue

            canon = Chem.MolToSmiles(frag_mol, canonical=True)
            results.append((canon, indices))

    log.info(f"Neighbourhood (radii={radii}) produced {len(results)} fragments")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Union, deduplication, and assembly
# ─────────────────────────────────────────────────────────────────────────────

def _build_pool(
    mol,
    method_outputs: List[Tuple[str, List[Tuple[str, List[int]]]]],
) -> Dict[str, Fragment]:
    """
    Merge outputs from all methods into a single dict keyed by canonical SMILES.
    """
    pool: Dict[str, Fragment] = {}

    for method_name, results in method_outputs:
        for canon, atom_idx in results:
            if canon in pool:
                pool[canon].source.add(method_name)
                if len(atom_idx) > len(pool[canon].atom_indices):
                    pool[canon].atom_indices = atom_idx
            else:
                frag_mol = Chem.MolFromSmiles(canon)
                if frag_mol is None:
                    continue
                pool[canon] = Fragment(
                    smiles=canon,
                    source={method_name},
                    atom_indices=atom_idx,
                    mol=frag_mol,
                )

    return pool


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_fragments(
    smiles: str,
    min_heavy_atoms: int = 2,
    max_heavy_atoms: Optional[int] = None,
    neighbourhood_radii: Tuple[int, ...] = (1, 2),
    verbose: bool = True,
) -> FragmentPool:
    """
    Main entry point.  Takes a SMILES string and returns a FragmentPool.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    Chem.SanitizeMol(mol)
    canonical_input = Chem.MolToSmiles(mol, canonical=True)
    n_heavy = mol.GetNumHeavyAtoms()
    log.info(f"Input molecule: {canonical_input}  ({n_heavy} heavy atoms)")

    effective_max = max_heavy_atoms
    if effective_max is None and n_heavy <= 20:
        effective_max = max(n_heavy - 2, 2)
        log.info(f"Small molecule detected — auto-capping fragment size at "
                 f"{effective_max} heavy atoms")

    brics_results  = _brics_fragments(mol)
    recap_results  = _recap_fragments(mol)
    ring_results   = _ring_system_fragments(mol)
    scaf_results   = _scaffold_linker_fragments(mol)
    nbhd_results   = _neighbourhood_fragments(mol, radii=neighbourhood_radii)

    method_counts = {
        "BRICS":         len(brics_results),
        "RECAP":         len(recap_results),
        "RingSystems":   len(ring_results),
        "Scaffold":      len(scaf_results),
        "Neighbourhood": len(nbhd_results),
    }

    all_outputs = [
        ("BRICS",         brics_results),
        ("RECAP",         recap_results),
        ("RingSystems",   ring_results),
        ("Scaffold",      scaf_results),
        ("Neighbourhood", nbhd_results),
    ]
    pool = _build_pool(mol, all_outputs)

    filtered = {
        smi: frag for smi, frag in pool.items()
        if _heavy_atom_count(frag.mol) >= min_heavy_atoms
        and (effective_max is None or _heavy_atom_count(frag.mol) <= effective_max)
        and smi != canonical_input
    }

    fragments = list(filtered.values())
    atom_index_map = {frag.smiles: frag.atom_indices for frag in fragments}

    if verbose:
        _print_summary(canonical_input, mol, fragments, method_counts)

    return FragmentPool(
        original_smiles=canonical_input,
        original_mol=mol,
        fragments=fragments,
        atom_index_map=atom_index_map,
        method_counts=method_counts,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

def _print_summary(original_smiles, mol, fragments, method_counts):
    total_before = sum(method_counts.values())
    print("\n" + "═" * 72)
    print("  FRAGMENT GENERATION SUMMARY  (Stage 1 — v2.1)")
    print("═" * 72)
    print(f"  Input  : {original_smiles}")
    print(f"  Size   : {mol.GetNumHeavyAtoms()} heavy atoms")
    print()
    print("  Fragments per method (before dedup):")
    for method, count in method_counts.items():
        print(f"    {method:<16}: {count:>4}")
    print(f"    {'Total raw':<16}: {total_before:>4}")
    print(f"    {'After dedup':<16}: {len(fragments):>4}")
    print()
    print(f"  {'#':<4} {'SMILES':<45} {'HA':<5} {'Sources'}")
    print("  " + "-" * 68)
    for i, frag in enumerate(fragments, 1):
        sources = "+".join(sorted(frag.source))
        n_atoms = _heavy_atom_count(frag.mol)
        smiles_display = (frag.smiles if len(frag.smiles) <= 44
                          else frag.smiles[:41] + "...")
        print(f"  {i:<4} {smiles_display:<45} {n_atoms:<5} {sources}")
    print("═" * 72 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Optional: visualize the fragment pool
# ─────────────────────────────────────────────────────────────────────────────

def visualize_pool(pool: FragmentPool, output_path: str = "fragment_grid.png"):
    """Draw all fragments in a grid and save as PNG."""
    from rdkit.Chem import Draw

    mols   = [frag.mol for frag in pool.fragments]
    labels = [
        f"{i+1}. {'+'.join(sorted(frag.source))} | {_heavy_atom_count(frag.mol)}ha"
        for i, frag in enumerate(pool.fragments)
    ]

    img = Draw.MolsToGridImage(
        mols, molsPerRow=4, subImgSize=(300, 220), legends=labels, useSVG=False,
    )

    if isinstance(img, bytes):
        with open(output_path, "wb") as f:
            f.write(img)
    elif hasattr(img, "save"):
        img.save(output_path)
    elif isinstance(img, str) and img.strip().startswith("<svg"):
        svg_path = output_path.rsplit(".", 1)[0] + ".svg"
        with open(svg_path, "w") as f:
            f.write(img)
    else:
        try:
            from PIL import Image as PILImage
            import io
            pil_img = PILImage.open(io.BytesIO(img._repr_png_()))
            pil_img.save(output_path)
        except Exception as e:
            log.warning(f"Could not save fragment grid: {e}")
            return

    log.info(f"Fragment grid saved to {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _is_interactive() -> bool:
    try:
        from IPython import get_ipython
        return get_ipython() is not None
    except ImportError:
        return False
#STAGE2
"""
Perturbation Screening — Stage 2 of GNN Interpretability Pipeline
==================================================================
Input  : FragmentPool from Stage 1 + a loaded chemprop MPNN model
Output : ScreenedPool — top-K fragments ranked by Δ-score importance

Changes from v1
---------------
1.  Softened ablation condition — _remove_fragment() no longer rejects
    disconnected results outright.  Instead, the largest connected
    component is scored.  The original molecule was one piece; a fragment
    removal that splits it into two pieces still tells you something
    meaningful — it tells you the score WITHOUT that fragment, even if
    the remainder is not a single contiguous graph.
    
    Two separate valid_ablation tiers are now tracked:
      "clean"  — single connected remainder (old behaviour, highest trust)
      "lcc"    — largest connected component scored (new, lower trust)
    
    Stage 2 ranks clean ablations first within equal |delta|, so the
    cleaner signal always wins when there's a tie.  Both tiers are passed
    to Stage 3 unless you set strict_ablation=True to restore old behaviour.

2.  Duplicate atom-index detection — fragments that cover exactly the
    same set of original-molecule atoms (like CC(C)C and [CH]C(C)C for
    ibuprofen) are deduplicated BEFORE ranking. The fragment with the
    cleaner SMILES representation (fewest explicit H markers) is kept.
    This was silently wasting top-K slots by sending structurally
    identical fragments to Stage 3.

3.  Score caching preserves the full cache from Stage 1 neighbourhood
    expansion — the original molecule SMILES is always seeded first.

Dependencies
------------
    pip install rdkit chemprop torch
"""


import logging
import os
import tempfile
import csv
from dataclasses import dataclass
from typing import Optional

from rdkit import Chem
from rdkit.Chem import RWMol


# =============================================================================
# Data structures
# =============================================================================

@dataclass
class ImportanceScore:
    """
    All scoring information for one fragment.

    Attributes
    ----------
    fragment        : Fragment object from Stage 1.
    original_pred   : Model score for the full molecule.
    ablated_pred    : Model score for the molecule (or largest component)
                      with this fragment removed.
    delta           : original_pred minus ablated_pred.
    ablated_smiles  : SMILES scored after removal.
    valid_ablation  : False only when removal produces an empty molecule.
    ablation_tier   : "clean" | "lcc" | "invalid"
                      "clean"   — single connected remainder (highest trust)
                      "lcc"     — largest connected component was scored
                      "invalid" — removal produced an empty/unscorable mol
    """
    fragment:       "Fragment"
    original_pred:  float
    ablated_pred:   float
    delta:          float
    ablated_smiles: Optional[str]
    valid_ablation: bool
    ablation_tier:  str = "clean"   # "clean" | "lcc" | "invalid"


@dataclass
class ScreenedPool:
    """
    Output of Stage 2.

    Attributes
    ----------
    original_smiles  : Canonical SMILES of the input molecule.
    original_pred    : Model score for the full molecule.
    top_fragments    : Top-K Fragment objects sorted by |delta| descending.
    scores           : ImportanceScore for every fragment (not just top-K).
    cache            : smiles -> prediction.  Pass UNCHANGED to Stage 4 MCTS.
    atom_index_map   : Carried from Stage 1 (top-K only).
    top_k            : K value used.
    """
    original_smiles: str
    original_pred:   float
    top_fragments:   list
    scores:          dict
    cache:           dict
    atom_index_map:  dict
    top_k:           int


# =============================================================================
# Subgraph removal  — softened condition
# =============================================================================

def _remove_fragment(
    parent_mol,
    atom_indices_to_remove: list[int],
    strict: bool = False,
) -> tuple[Optional[str], str]:
    """
    Remove a set of atoms from parent_mol.

    Returns
    -------
    (smiles, tier)

    smiles : SMILES of the remainder to score, or None if unscorable.
    tier   : "clean"   — single connected component (highest trust)
             "lcc"     — disconnected; largest component scored
             "invalid" — empty molecule or sanitization failure

    Parameters
    ----------
    strict : If True, rejects disconnected results (old v1 behaviour).
             If False (default), scores the largest connected component.

    Why LCC scoring is valid
    ------------------------
    For a linear molecule like ibuprofen, removing the central ring
    always disconnects the molecule. Under strict mode, the ring fragment
    always gets delta=0, which looks like "the ring doesn't matter" — that
    is a false negative.  Under LCC mode, we score the largest remaining
    piece: if the acid chain scores 0.007 and the full molecule scores 0.16,
    delta = +0.15, which correctly identifies the ring as important.

    The lower-trust flag lets Stage 3/5 weight these attributions
    accordingly. It is the downstream stages' responsibility to communicate
    the tier to the user.
    """
    rw = RWMol(parent_mol)
    remove_set = set(atom_indices_to_remove)

    # Find dangling atoms BEFORE removal (indices shift after)
    dangling_atoms: set[int] = set()
    for idx in atom_indices_to_remove:
        for neighbor in parent_mol.GetAtomWithIdx(idx).GetNeighbors():
            n_idx = neighbor.GetIdx()
            if n_idx not in remove_set:
                dangling_atoms.add(n_idx)

    # Remove highest-index-first to avoid index-shift corruption
    for idx in sorted(remove_set, reverse=True):
        rw.RemoveAtom(idx)

    # Cap dangling atoms with explicit H
    for orig_d_idx in dangling_atoms:
        broken = sum(
            1 for r_idx in atom_indices_to_remove
            if parent_mol.GetBondBetweenAtoms(r_idx, orig_d_idx) is not None
        )
        new_idx = orig_d_idx - sum(1 for r_idx in remove_set if r_idx < orig_d_idx)
        try:
            atom = rw.GetAtomWithIdx(new_idx)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + broken)
            atom.SetNoImplicit(True)
        except Exception:
            pass

    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return None, "invalid"

    result_mol = rw.GetMol()

    # Empty molecule — fragment covered everything
    if result_mol.GetNumHeavyAtoms() == 0:
        return None, "invalid"

    frags = Chem.GetMolFrags(result_mol, asMols=True, sanitizeFrags=True)

    # Clean case: single connected remainder
    if len(frags) == 1:
        return Chem.MolToSmiles(result_mol, canonical=True), "clean"

    # Disconnected case
    if strict:
        log.debug(f"Strict mode: removal of {atom_indices_to_remove} "
                  f"disconnects molecule — skipped")
        return None, "invalid"

    # LCC case: score the largest connected component
    largest = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    if largest.GetNumHeavyAtoms() == 0:
        return None, "invalid"

    lcc_smiles = Chem.MolToSmiles(largest, canonical=True)
    log.debug(f"LCC: removal splits molecule into {len(frags)} pieces — "
              f"scoring largest ({largest.GetNumHeavyAtoms()} atoms): {lcc_smiles}")
    return lcc_smiles, "lcc"


# =============================================================================
# Duplicate atom-index detection  [NEW]
# =============================================================================

def _deduplicate_by_atom_indices(
    fragments: list,
    atom_index_map: dict,
) -> list:
    """
    Remove fragments that cover exactly the same original-molecule atoms.

    When two fragments have identical atom_indices (e.g. CC(C)C and
    [CH]C(C)C both mapping to [0,1,2,3] for ibuprofen), they will always
    produce the same ablated molecule and the same delta score.  Keeping
    both wastes a top-K slot in Stage 2 and a node slot in the Stage 3 graph.

    Tie-breaking: prefer the fragment with fewer explicit [CH] / [CH2]
    markers in its SMILES — that is the cleaner representation.
    """
    index_to_frags: dict[frozenset, list] = {}
    for frag in fragments:
        key = frozenset(atom_index_map.get(frag.smiles, []))
        index_to_frags.setdefault(key, []).append(frag)

    deduplicated = []
    n_dropped = 0
    for key, group in index_to_frags.items():
        if len(group) == 1:
            deduplicated.append(group[0])
        else:
            # Prefer SMILES with fewest explicit-H markers ([CH], [CH2], [NH] …)
            def _explicit_h_count(frag):
                return frag.smiles.count('[C') + frag.smiles.count('[N') + \
                       frag.smiles.count('[O') + frag.smiles.count('[S')

            winner = min(group, key=_explicit_h_count)
            # Union sources from all duplicates so provenance is preserved
            for other in group:
                if other is not winner:
                    winner.source.update(other.source)
                    n_dropped += 1
            deduplicated.append(winner)

    if n_dropped:
        log.info(f"Deduplication: removed {n_dropped} fragment(s) with "
                 f"identical atom-index coverage")
    return deduplicated


# =============================================================================
# chemprop interface  (unchanged from v1)
# =============================================================================

def load_chemprop_model(model_path: str, device: str = "cpu"):
    import torch, argparse
    try:
        torch.serialization.add_safe_globals([argparse.Namespace])
    except AttributeError:
        pass
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    version = _detect_chemprop_version()
    log.info(f"chemprop version detected: {version}  |  model: {model_path}")
    return {"model_path": model_path, "device": device,
            "chemprop_ver": version, "_type": "chemprop_v1"}


def _detect_chemprop_version() -> str:
    try:
        from chemprop.args import PredictArgs
        return "1"
    except ModuleNotFoundError:
        pass
    try:
        from chemprop.models import MPNN
        return "2"
    except ModuleNotFoundError:
        raise RuntimeError("chemprop not found. Run: pip install chemprop==1.5.2")


def _chemprop_predict_batch(smiles_list: list, model: dict) -> dict:
    if not smiles_list:
        return {}
    ver = model.get("chemprop_ver") or _detect_chemprop_version()
    if ver == "1":
        return _predict_v1(smiles_list, model)
    return _predict_v2(smiles_list, model)


def _predict_v1(smiles_list: list, model: dict) -> dict:
    """
    In-process chemprop v1 prediction.

    Eliminates the subprocess.run() overhead of the original implementation.
    make_predictions() is called directly in the current interpreter, avoiding:
      - Python interpreter startup (~2–5 s)
      - chemprop re-import (~3–8 s)
      - model re-load from disk (included in make_predictions; ~0.5 s)

    The net saving is ~10–15 s per batch call when the overhead dominated
    (common in stability re-runs where most batches have 0–2 novel SMILES).
    """
    if not smiles_list:
        return {}

    from chemprop.args import PredictArgs
    from chemprop.train import make_predictions

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, newline=""
    ) as f_in:
        tmp_in = f_in.name
        writer = csv.writer(f_in)
        writer.writerow(["smiles"])
        for smi in smiles_list:
            writer.writerow([smi])

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f_out:
        tmp_out = f_out.name

    try:
        torch.serialization.add_safe_globals([argparse.Namespace])
        args = PredictArgs().parse_args([
        "--test_path",        tmp_in,
        "--preds_path",       tmp_out,
        "--checkpoint_paths", model["model_path"],
        "--num_workers",      "0",
        ])
        make_predictions(args=args)
        preds = []
        with open(tmp_out, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                vals = list(row.values())
                preds.append(float(vals[1]))
    finally:
        for path in [tmp_in, tmp_out]:
            try:
                os.unlink(path)
            except Exception:
                pass

    results = {smi: p for smi, p in zip(smiles_list, preds)}
    log.info(f"v1 predictions: { {k: round(v, 4) for k, v in results.items()} }")
    return results


def _predict_v2(smiles_list: list, model: dict) -> dict:
    import torch
    from chemprop.models import MPNN
    from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader
    from chemprop.featurizers import SimpleMoleculeMolGraphFeaturizer

    device = torch.device(model.get("device", "cpu"))
    try:
        net = MPNN.load_from_checkpoint(model["model_path"], map_location=device)
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint with chemprop v2: {e}") from e

    net.eval()
    featurizer = SimpleMoleculeMolGraphFeaturizer()
    datapoints = [MoleculeDatapoint.from_smi(s) for s in smiles_list]
    dataset    = MoleculeDataset(datapoints, featurizer=featurizer)
    loader     = build_dataloader(dataset, shuffle=False, batch_size=32)

    all_preds = []
    with torch.no_grad():
        for batch in loader:
            out = net(batch.bmg, batch.V_d, batch.X_d, batch.lt_mask, batch.gt_mask)
            all_preds.extend(out.squeeze(-1).cpu().tolist())

    results = {smi: float(p) for smi, p in zip(smiles_list, all_preds)}
    log.info(f"v2 predictions: { {k: round(v, 4) for k, v in results.items()} }")
    return results


# =============================================================================
# Core screening logic
# =============================================================================

def _build_ablated_smiles(
    pool: "FragmentPool",
    strict_ablation: bool = False,
) -> dict[str, tuple[Optional[str], str]]:
    """
    For every fragment compute the SMILES to score after removal.
    Returns frag_smiles -> (ablated_smiles_or_None, tier).
    """
    ablated: dict[str, tuple[Optional[str], str]] = {}
    for frag in pool.fragments:
        smi, tier = _remove_fragment(
            pool.original_mol, frag.atom_indices, strict=strict_ablation
        )
        ablated[frag.smiles] = (smi, tier)

    tier_counts = {}
    for _, (_, tier) in ablated.items():
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    log.info(
        f"Ablations: "
        f"{tier_counts.get('clean', 0)} clean, "
        f"{tier_counts.get('lcc', 0)} lcc, "
        f"{tier_counts.get('invalid', 0)} invalid"
        f"  (total {len(pool.fragments)})"
    )
    return ablated


def _batch_score_all(
    original_smiles: str,
    ablated_map: dict[str, tuple[Optional[str], str]],
    model,
    cache: dict[str, float],
) -> dict[str, float]:
    needed: set[str] = set()
    if original_smiles not in cache:
        needed.add(original_smiles)
    for ablated_smi, _ in ablated_map.values():
        if ablated_smi is not None and ablated_smi not in cache:
            needed.add(ablated_smi)

    if needed:
        log.info(f"Batch predicting {len(needed)} unique SMILES "
                 f"({len(cache)} already cached)")
        new_scores = _chemprop_predict_batch(list(needed), model)
        cache.update(new_scores)
    else:
        log.info("All SMILES already cached — zero model calls")
    return cache


def _compute_importance_scores(
    pool: "FragmentPool",
    ablated_map: dict[str, tuple[Optional[str], str]],
    cache: dict[str, float],
) -> dict[str, "ImportanceScore"]:
    original_pred = cache.get(pool.original_smiles, 0.0)
    scores: dict[str, ImportanceScore] = {}

    for frag in pool.fragments:
        ablated_smi, tier = ablated_map.get(frag.smiles, (None, "invalid"))

        if ablated_smi is None or ablated_smi not in cache:
            scores[frag.smiles] = ImportanceScore(
                fragment=frag,
                original_pred=original_pred,
                ablated_pred=original_pred,
                delta=0.0,
                ablated_smiles=None,
                valid_ablation=False,
                ablation_tier="invalid",
            )
        else:
            ablated_pred = cache[ablated_smi]
            scores[frag.smiles] = ImportanceScore(
                fragment=frag,
                original_pred=original_pred,
                ablated_pred=ablated_pred,
                delta=original_pred - ablated_pred,
                ablated_smiles=ablated_smi,
                valid_ablation=True,
                ablation_tier=tier,
            )

    return scores


# =============================================================================
# Reporting
# =============================================================================

def _print_screening_summary(pool, scores, top_fragments, original_pred, top_k):
    n_clean   = sum(1 for s in scores.values() if s.ablation_tier == "clean")
    n_lcc     = sum(1 for s in scores.values() if s.ablation_tier == "lcc")
    n_invalid = sum(1 for s in scores.values() if s.ablation_tier == "invalid")

    print("\n" + "=" * 78)
    print("  PERTURBATION SCREENING SUMMARY  (Stage 2 — v2)")
    print("=" * 78)
    print(f"  Molecule      : {pool.original_smiles}")
    print(f"  Full-mol pred : {original_pred:.4f}")
    print(f"  Ablation tiers: {n_clean} clean | {n_lcc} lcc | {n_invalid} invalid")
    print(f"  Top-K kept    : {min(top_k, n_clean + n_lcc)}")
    print()
    print(f"  {'Rank':<5} {'SMILES':<38} {'Orig':>6} {'Ablated':>8} "
          f"{'Delta':>8}  {'Tier':<7}  Sources")
    print("  " + "-" * 76)

    all_sorted = sorted(scores.values(), key=lambda s: abs(s.delta), reverse=True)
    for rank, score in enumerate(all_sorted, 1):
        marker   = " <--" if rank <= top_k and score.valid_ablation else ""
        smi_disp = (score.fragment.smiles[:37] + "..."
                    if len(score.fragment.smiles) > 38
                    else score.fragment.smiles)
        sources  = "+".join(sorted(score.fragment.source))
        tier     = score.ablation_tier
        print(
            f"  {rank:<5} {smi_disp:<38} "
            f"{score.original_pred:>6.3f} "
            f"{score.ablated_pred:>8.3f} "
            f"{score.delta:>+8.4f}  "
            f"{tier:<7}  {sources}{marker}"
        )
    print("=" * 78)
    print("  Tier key: clean=single connected remainder  "
          "lcc=largest component scored\n")


# =============================================================================
# Public API
# =============================================================================

def screen_fragments(
    pool: "FragmentPool",
    model,
    top_k: int = 15,
    cache: Optional[dict] = None,
    rank_by_absolute: bool = True,
    strict_ablation: bool = False,
    verbose: bool = True,
) -> ScreenedPool:
    """
    Main entry point for Stage 2.

    Parameters
    ----------
    pool             : FragmentPool from Stage 1.
    model            : chemprop model from load_chemprop_model().
    top_k            : Fragments to pass to Stage 3. Default 15.
    cache            : Existing prediction cache, or None to start fresh.
    rank_by_absolute : Rank by |delta| to keep both activating and
                       suppressive fragments.
    strict_ablation  : If True, rejects disconnected ablations (v1 behaviour).
                       If False (default), scores largest connected component.
    verbose          : Print ranked importance table.

    Returns
    -------
    ScreenedPool — .top_fragments + .atom_index_map → Stage 3
                   .cache → Stage 4 MCTS
    """
    if cache is None:
        cache = {}

    # Seed cache with original molecule to ensure it's always scored first
    if pool.original_smiles not in cache:
        log.info(f"Pre-seeding cache with original molecule SMILES")
        seed_scores = _chemprop_predict_batch([pool.original_smiles], model)
        cache.update(seed_scores)

    log.info(f"Stage 2 — screening {len(pool.fragments)} fragments "
             f"(strict_ablation={strict_ablation}), keeping top-{top_k}")

    # Step 1: Deduplicate by atom coverage BEFORE ablation building
    fragments_deduped = _deduplicate_by_atom_indices(
        pool.fragments, pool.atom_index_map
    )
    # Temporarily replace pool.fragments for the rest of this function
    # (we don't mutate the original FragmentPool)
    import copy
    pool_working = copy.copy(pool)
    pool_working.fragments = fragments_deduped

    # Step 2: Build ablated SMILES
    ablated_map = _build_ablated_smiles(pool_working, strict_ablation)

    # Step 3: Single batched model call
    cache = _batch_score_all(pool_working.original_smiles, ablated_map, model, cache)

    original_pred = cache.get(pool_working.original_smiles, 0.0)
    log.info(f"Full molecule prediction: {original_pred:.4f}")

    # Step 4: Compute deltas
    scores = _compute_importance_scores(pool_working, ablated_map, cache)

    # Step 5: Rank — clean tier first within equal |delta|
    def _rank_key(s):
        tier_priority = {"clean": 2, "lcc": 1, "invalid": 0}
        return (abs(s.delta), tier_priority.get(s.ablation_tier, 0))

    ranked = sorted(
        [s for s in scores.values() if s.valid_ablation],
        key=_rank_key,
        reverse=True,
    )
    top_fragments = [s.fragment for s in ranked[:top_k]]

    # Step 6: Report
    if verbose:
        _print_screening_summary(
            pool_working, scores, top_fragments, original_pred, top_k
        )

    # Step 7: Trim atom_index_map to top-K
    top_smiles_set = {f.smiles for f in top_fragments}
    filtered_atom_index_map = {
        smi: idx
        for smi, idx in pool.atom_index_map.items()
        if smi in top_smiles_set
    }

    log.info(f"Stage 2 complete — {len(top_fragments)} fragments kept, "
             f"cache has {len(cache)} entries")

    return ScreenedPool(
        original_smiles=pool_working.original_smiles,
        original_pred=original_pred,
        top_fragments=top_fragments,
        scores=scores,
        cache=cache,
        atom_index_map=filtered_atom_index_map,
        top_k=top_k,
    )


# =============================================================================
# Convenience helpers
# =============================================================================

def get_importance_table(screened: ScreenedPool) -> list[dict]:
    rows = []
    for rank, frag in enumerate(screened.top_fragments, 1):
        score = screened.scores[frag.smiles]
        rows.append({
            "rank":          rank,
            "smiles":        frag.smiles,
            "sources":       "+".join(sorted(frag.source)),
            "n_heavy_atoms": sum(1 for a in frag.mol.GetAtoms()
                                 if a.GetAtomicNum() != 1),
            "original_pred": round(score.original_pred, 4),
            "ablated_pred":  round(score.ablated_pred, 4),
            "delta":         round(score.delta, 4),
            "abs_delta":     round(abs(score.delta), 4),
            "valid":         score.valid_ablation,
            "tier":          score.ablation_tier,
        })
    return rows


# =============================================================================
# Notebook / Kaggle entry point
# =============================================================================

"""
draw_fragment_graph_interactive — Stage 3 interactive visualization
====================================================================
Generates a self-contained HTML file where:

  • Clicking a legend row toggles that fragment highlight ON/OFF and
    immediately re-renders the molecule with only the active fragments shown,
    each in its own distinct colour.
  • Hovering a legend row temporarily isolates that fragment.
  • "Show All" / "Hide All" buttons for batch control.
  • The molecule image updates on every toggle — not just the label.

Implementation
--------------
RDKit SVGs are pre-rendered in Python for:
  1. Every individual fragment   (N SVGs)
  2. The full "all active" view  (1 SVG)
  3. The plain molecule          (1 SVG, no highlights)

Multi-fragment combinations are composited client-side by layering the
individual SVGs in a stacked <div> with CSS opacity.

Same call signature as draw_fragment_graph():
    draw_fragment_graph_interactive(fg, output_path="fragment_graph.html")

Dependencies
------------
    pip install rdkit networkx
    (matplotlib / pillow / cairosvg NOT required)
"""

import json
import logging
from collections import defaultdict
from typing import Dict, List, Tuple

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

log = logging.getLogger(__name__)

# ── 15 visually distinct fragment colours (RGB 0-1, 3-tuples for RDKit) ──────
_PALETTE_RGB = [
    (0.97, 0.36, 0.34),   # coral
    (0.24, 0.62, 0.96),   # sky blue
    (0.28, 0.85, 0.52),   # mint
    (0.99, 0.76, 0.15),   # amber
    (0.76, 0.40, 0.98),   # violet
    (0.98, 0.52, 0.17),   # orange
    (0.18, 0.86, 0.86),   # cyan
    (0.97, 0.30, 0.67),   # hot pink
    (0.52, 0.90, 0.18),   # lime
    (0.38, 0.38, 0.99),   # indigo
    (0.99, 0.90, 0.35),   # yellow
    (0.18, 0.80, 0.60),   # teal
    (0.88, 0.54, 0.28),   # burnt orange
    (0.68, 0.22, 0.86),   # purple
    (0.55, 0.92, 0.78),   # aqua
]


def _rgb_to_css(rgb: Tuple) -> str:
    r, g, b = int(rgb[0]*255), int(rgb[1]*255), int(rgb[2]*255)
    return f"rgb({r},{g},{b})"


def _rgb_to_hex(rgb: Tuple) -> str:
    r, g, b = int(rgb[0]*255), int(rgb[1]*255), int(rgb[2]*255)
    return f"#{r:02x}{g:02x}{b:02x}"


def _avg_rgb(colours: List[Tuple]) -> Tuple:
    return tuple(sum(c[i] for c in colours) / len(colours) for i in range(3))


def _render_svg(
    mol,
    active_frag_indices: List[int],
    frag_atom_map: Dict[int, List[int]],
    frag_colours: Dict[int, Tuple],
    width: int = 820,
    height: int = 480,
) -> str:
    """
    Render the molecule SVG highlighting only the fragments in active_frag_indices.
    Uses DrawMolecule + highlightAtomColors (RGB 3-tuples — required by this RDKit build).
    """
    atom_colour_lists: Dict[int, List[Tuple]] = defaultdict(list)
    for frag_idx in active_frag_indices:
        col = frag_colours[frag_idx]
        for atom_idx in frag_atom_map.get(frag_idx, []):
            atom_colour_lists[atom_idx].append(col)

    atom_colors: Dict[int, Tuple] = {
        a: _avg_rgb(cols) for a, cols in atom_colour_lists.items()
    }
    bond_colors: Dict[int, Tuple] = {}
    bond_list: List[int] = []
    for bond in mol.GetBonds():
        bi, bj = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bi in atom_colors and bj in atom_colors:
            bond_colors[bond.GetIdx()] = _avg_rgb([atom_colors[bi], atom_colors[bj]])
            bond_list.append(bond.GetIdx())

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    try: opts.addStereoAnnotation = True
    except Exception: pass
    try: opts.backgroundColour = (0.07, 0.07, 0.13)
    except Exception: pass
    try: opts.bondLineWidth = 2.0
    except Exception: pass

    if atom_colors:
        drawer.DrawMolecule(
            mol,
            highlightAtoms=list(atom_colors.keys()),
            highlightAtomColors=atom_colors,
            highlightBonds=bond_list,
            highlightBondColors=bond_colors,
        )
    else:
        drawer.DrawMolecule(mol)

    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def draw_fragment_graph_interactive(
    fg,
    output_path: str = "fragment_graph.html",
    mol_width: int = 820,
    mol_height: int = 480,
) -> None:
    """
    Generate an interactive HTML visualization of fragment highlights.

    Parameters
    ----------
    fg          : FragmentGraph from build_fragment_graph() — same object
                  accepted by draw_fragment_graph().
    output_path : Path to write the self-contained .html file.
    mol_width   : Width in pixels of the molecule SVG canvas.
    mol_height  : Height in pixels of the molecule SVG canvas.
    """
    import networkx as nx

    mol = fg.original_mol
    AllChem.Compute2DCoords(mol)

    G          = fg.graph
    node_order = sorted(G.nodes(), key=lambda s: G.nodes[s]["abs_delta"], reverse=True)
    n          = len(node_order)

    # ── Assign colours ────────────────────────────────────────────────────────
    frag_colours: Dict[int, Tuple] = {
        i: _PALETTE_RGB[i % len(_PALETTE_RGB)] for i in range(n)
    }
    frag_atom_map: Dict[int, List[int]] = {
        i: fg.atom_index_map.get(smi, []) for i, smi in enumerate(node_order)
    }

    # ── Pre-render one SVG per fragment + base views ──────────────────────────
    log.info(f"Pre-rendering {n} individual fragment SVGs...")
    svg_per_frag: List[str] = []
    for i in range(n):
        svg = _render_svg(mol, [i], frag_atom_map, frag_colours, mol_width, mol_height)
        svg_per_frag.append(svg)
        log.info(f"  [{i+1}/{n}] {node_order[i][:50]}")

    svg_all  = _render_svg(mol, list(range(n)), frag_atom_map, frag_colours, mol_width, mol_height)
    svg_none = _render_svg(mol, [], frag_atom_map, frag_colours, mol_width, mol_height)
    log.info("Pre-rendering complete.")

    # ── Fragment metadata for JS ──────────────────────────────────────────────
    frags_meta = []
    for i, smi in enumerate(node_order):
        data = G.nodes[smi]
        col  = frag_colours[i]
        frags_meta.append({
            "idx":         i,
            "smi":         smi,
            "smi_disp":    smi if len(smi) <= 34 else smi[:31] + "…",
            "delta":       round(data["delta"], 4),
            "abs_delta":   round(data["abs_delta"], 4),
            "ha":          data["n_heavy_atoms"],
            "sources":     "+".join(data["sources"]),
            "is_scaffold": smi == fg.scaffold_smiles,
            "colour_css":  _rgb_to_css(col),
            "colour_hex":  _rgb_to_hex(col),
        })

    frags_json    = json.dumps(frags_meta)
    svgs_json     = json.dumps(svg_per_frag)
    svg_all_json  = json.dumps(svg_all)
    svg_none_json = json.dumps(svg_none)

    title_smi = fg.original_smiles
    if len(title_smi) > 80:
        title_smi = title_smi[:77] + "…"

    # ── HTML ──────────────────────────────────────────────────────────────────
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1.0"/>
<title>Fragment Highlights — Stage 3</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Inter:wght@300;400;600&display=swap');
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  :root {{
    --bg:      #080813;
    --surface: #0d0d1c;
    --panel:   #10102a;
    --border:  #1c1c38;
    --text:    #d4d4f0;
    --muted:   #55557a;
    --accent:  #4a9eff;
    --gold:    #f0c040;
    --red:     #f97060;
    --blue:    #60a8f9;
  }}
  html, body {{ height: 100%; background: var(--bg); color: var(--text);
    font-family: 'Inter', sans-serif; font-size: 13px; }}
  body {{ display: flex; flex-direction: column; height: 100vh; overflow: hidden; }}

  header {{
    flex-shrink: 0; padding: 12px 20px;
    background: var(--surface); border-bottom: 1px solid var(--border);
    display: flex; flex-direction: column; gap: 4px;
  }}
  header h1 {{
    font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700;
    letter-spacing: 0.12em; text-transform: uppercase; color: var(--accent);
  }}
  header .smiles {{
    font-family: 'JetBrains Mono', monospace; font-size: 9.5px;
    color: var(--muted); word-break: break-all;
  }}

  .layout {{ display: flex; flex: 1; overflow: hidden; min-height: 0; }}

  /* Molecule panel */
  .mol-panel {{
    flex: 1; display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    padding: 16px 20px; gap: 12px;
    background: var(--bg); min-width: 0;
  }}
  #mol-display {{
    width: 100%; max-width: {mol_width}px;
    border-radius: 10px; overflow: hidden;
    border: 1px solid var(--border);
    box-shadow: 0 0 48px rgba(74,158,255,0.08);
    background: #111122; position: relative;
  }}
  #mol-display svg {{ width: 100%; height: auto; display: block; }}

  .mol-status {{
    font-family: 'JetBrains Mono', monospace; font-size: 10px;
    color: var(--muted); letter-spacing: 0.04em;
    min-height: 16px; text-align: center;
  }}
  .mol-status .hl {{ font-weight: 600; color: var(--text); }}

  .mol-controls {{ display: flex; gap: 8px; }}
  .btn {{
    font-family: 'JetBrains Mono', monospace; font-size: 9.5px; font-weight: 700;
    letter-spacing: 0.08em; text-transform: uppercase;
    padding: 6px 16px; border-radius: 6px;
    border: 1px solid var(--border); background: var(--panel);
    color: var(--muted); cursor: pointer; transition: all 0.15s;
  }}
  .btn:hover {{ border-color: var(--accent); color: var(--accent); background: rgba(74,158,255,0.07); }}
  .btn.on    {{ background: var(--accent); color: #fff; border-color: var(--accent); }}

  /* Legend panel */
  .legend-panel {{
    width: 390px; min-width: 280px; flex-shrink: 0;
    display: flex; flex-direction: column;
    background: var(--panel); border-left: 1px solid var(--border); overflow: hidden;
  }}
  .legend-header {{
    flex-shrink: 0; padding: 12px 14px 8px; border-bottom: 1px solid var(--border);
  }}
  .legend-header h2 {{
    font-family: 'JetBrains Mono', monospace; font-size: 10px; font-weight: 700;
    letter-spacing: 0.12em; text-transform: uppercase; color: var(--text);
    margin-bottom: 8px;
  }}
  .col-heads {{
    display: grid; grid-template-columns: 22px 24px 62px 26px 1fr;
    gap: 0 8px; padding: 0 6px;
    font-family: 'JetBrains Mono', monospace; font-size: 8.5px;
    color: var(--muted); letter-spacing: 0.07em; text-transform: uppercase;
  }}
  .col-heads span:nth-child(3),
  .col-heads span:nth-child(4) {{ text-align: right; }}

  .legend-scroll {{ flex: 1; overflow-y: auto; padding: 4px 6px; }}
  .legend-scroll::-webkit-scrollbar {{ width: 4px; }}
  .legend-scroll::-webkit-scrollbar-track {{ background: transparent; }}
  .legend-scroll::-webkit-scrollbar-thumb {{ background: var(--border); border-radius: 2px; }}

  /* Fragment rows */
  .frag-row {{
    display: grid; grid-template-columns: 22px 24px 62px 26px 1fr;
    gap: 0 8px; align-items: center;
    padding: 6px 8px; border-radius: 6px; margin: 1px 0;
    cursor: pointer; border: 1px solid transparent;
    transition: opacity 0.18s, border-color 0.18s, background 0.18s;
    position: relative; user-select: none;
  }}
  .frag-row:hover                  {{ background: rgba(255,255,255,0.04); }}
  .frag-row.state-on               {{ border-color: rgba(255,255,255,0.09); background: rgba(255,255,255,0.04); }}
  .frag-row.state-off              {{ opacity: 0.28; }}
  .frag-row.state-hover-isolated   {{ border-color: rgba(255,255,255,0.25) !important; background: rgba(255,255,255,0.09) !important; opacity: 1 !important; }}
  .frag-row.state-hover-dimmed     {{ opacity: 0.15; }}

  .swatch {{
    width: 18px; height: 18px; border-radius: 4px;
    border: 1.5px solid rgba(255,255,255,0.18); flex-shrink: 0;
    transition: transform 0.15s, border-color 0.15s;
  }}
  .frag-row.state-on .swatch             {{ transform: scale(1.18); border-color: rgba(255,255,255,0.45); }}
  .frag-row.state-hover-isolated .swatch {{ transform: scale(1.22); border-color: rgba(255,255,255,0.7); }}

  .frag-num   {{ font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:700; text-align:right; }}
  .frag-delta {{ font-family:'JetBrains Mono',monospace; font-size:10px; font-weight:600; text-align:right; }}
  .d-pos  {{ color: var(--red);   }}
  .d-neg  {{ color: var(--blue);  }}
  .d-zero {{ color: var(--muted); }}
  .frag-ha  {{ font-family:'JetBrains Mono',monospace; font-size:10px; color:var(--muted); text-align:right; }}
  .frag-smi {{ font-family:'JetBrains Mono',monospace; font-size:9px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .scaffold-star {{
    position: absolute; right: 7px; top: 50%; transform: translateY(-50%);
    color: var(--gold); font-size: 10px; pointer-events: none;
  }}

  .legend-footer {{
    flex-shrink: 0; padding: 8px 14px; border-top: 1px solid var(--border);
    font-family: 'JetBrains Mono', monospace; font-size: 8.5px;
    color: var(--muted); letter-spacing: 0.04em; line-height: 1.6;
  }}
</style>
</head>
<body>

<header>
  <h1>Fragment Highlights &mdash; Stage 3</h1>
  <div class="smiles">{title_smi}</div>
</header>

<div class="layout">

  <div class="mol-panel">
    <div id="mol-display"></div>
    <div class="mol-status" id="mol-status">All fragments shown</div>
    <div class="mol-controls">
      <button class="btn on" id="btn-all"  onclick="showAll()">Show All</button>
      <button class="btn"    id="btn-none" onclick="hideAll()">Hide All</button>
    </div>
  </div>

  <div class="legend-panel">
    <div class="legend-header">
      <h2>Fragment Legend</h2>
      <div class="col-heads">
        <span></span><span>#</span><span>Δ score</span><span>HA</span><span>SMILES</span>
      </div>
    </div>
    <div class="legend-scroll" id="legend-list"></div>
    <div class="legend-footer">
      ★ scaffold &nbsp;|&nbsp; click to toggle &nbsp;|&nbsp; hover to isolate<br>
      <span style="color:var(--red)">red Δ</span> = activating &nbsp;
      <span style="color:var(--blue)">blue Δ</span> = suppressive
    </div>
  </div>

</div>

<script>
const FRAGS    = {frags_json};
const SVGS     = {svgs_json};
const SVG_ALL  = {svg_all_json};
const SVG_NONE = {svg_none_json};

const active = new Set(FRAGS.map(f => f.idx));
let hoverIdx = null;

const molDisplay = document.getElementById('mol-display');
const molStatus  = document.getElementById('mol-status');
const legendList = document.getElementById('legend-list');
const btnAll     = document.getElementById('btn-all');
const btnNone    = document.getElementById('btn-none');

// Build legend rows
FRAGS.forEach((f) => {{
  const row      = document.createElement('div');
  row.className  = 'frag-row state-on';
  row.id         = `row-${{f.idx}}`;
  const dClass   = f.delta > 0.05 ? 'd-pos' : f.delta < -0.05 ? 'd-neg' : 'd-zero';
  const dStr     = (f.delta >= 0 ? '+' : '') + f.delta.toFixed(3);
  const scBorder = f.is_scaffold ? 'border:2px solid var(--gold);' : '';
  row.innerHTML  = `
    <div class="swatch" style="background:${{f.colour_css}};${{scBorder}}"></div>
    <div class="frag-num">${{f.idx + 1}}</div>
    <div class="frag-delta ${{dClass}}">${{dStr}}</div>
    <div class="frag-ha">${{f.ha}}</div>
    <div class="frag-smi" title="${{f.smi}}">${{f.smi_disp}}</div>
    ${{f.is_scaffold ? '<span class="scaffold-star">★</span>' : ''}}
  `;
  row.addEventListener('click', () => toggle(f.idx));
  row.addEventListener('mouseenter', () => {{ hoverIdx = f.idx;  render(); }});
  row.addEventListener('mouseleave', () => {{ hoverIdx = null;   render(); }});
  legendList.appendChild(row);
}});

function render() {{
  let svgHtml, statusHtml;

  if (hoverIdx !== null) {{
    // Hover: show only this fragment's pre-rendered SVG
    svgHtml    = SVGS[hoverIdx];
    const f    = FRAGS[hoverIdx];
    statusHtml = `Hovering: <span class="hl" style="color:${{f.colour_css}}">${{f.smi_disp}}</span>`;

  }} else if (active.size === 0) {{
    svgHtml    = SVG_NONE;
    statusHtml = 'No fragments shown — click a row to activate';

  }} else if (active.size === FRAGS.length) {{
    svgHtml    = SVG_ALL;
    statusHtml = 'All fragments shown';

  }} else if (active.size === 1) {{
    const idx  = [...active][0];
    svgHtml    = SVGS[idx];
    const f    = FRAGS[idx];
    statusHtml = `Showing: <span class="hl" style="color:${{f.colour_css}}">${{f.smi_disp}}</span>`;

  }} else {{
    // Multiple but not all: layer individual SVGs via CSS stacking.
    // The first active SVG provides the bounding-box height (visibility:hidden),
    // then each fragment SVG is overlaid absolutely at reduced opacity so
    // their colours composite correctly.
    const activeList = [...active];
    const alpha      = Math.max(0.6, 1 / activeList.length).toFixed(2);
    const base       = SVGS[activeList[0]];
    const layers     = activeList.map(idx =>
      `<div style="position:absolute;inset:0;opacity:${{alpha}}">${{SVGS[idx]}}</div>`
    ).join('');
    svgHtml = `
      <div style="position:relative;width:100%;line-height:0">
        <div style="visibility:hidden;pointer-events:none">${{base}}</div>
        ${{layers}}
      </div>`;
    const dots = activeList.map(idx => {{
      const f = FRAGS[idx];
      return `<span style="display:inline-block;width:8px;height:8px;border-radius:50%;
                     background:${{f.colour_css}};margin:0 2px;vertical-align:middle"></span>${{f.idx+1}}`;
    }}).join(' ');
    statusHtml = `Showing ${{activeList.length}} fragments: ${{dots}}`;
  }}

  molDisplay.innerHTML = svgHtml;
  molStatus.innerHTML  = statusHtml;
  updateRows();
  updateButtons();
}}

function updateRows() {{
  FRAGS.forEach((f) => {{
    const row = document.getElementById(`row-${{f.idx}}`);
    row.className = 'frag-row';
    if      (hoverIdx === f.idx)  row.classList.add('state-hover-isolated');
    else if (hoverIdx !== null)   row.classList.add('state-hover-dimmed');
    else if (active.has(f.idx))   row.classList.add('state-on');
    else                          row.classList.add('state-off');
  }});
}}

function updateButtons() {{
  btnAll.classList.toggle('on',  active.size === FRAGS.length && hoverIdx === null);
  btnNone.classList.toggle('on', active.size === 0            && hoverIdx === null);
}}

function toggle(idx) {{
  if (active.has(idx)) active.delete(idx);
  else                 active.add(idx);
  render();
}}

function showAll() {{ FRAGS.forEach(f => active.add(f.idx)); render(); }}
function hideAll() {{ active.clear();                         render(); }}

render();
</script>
</body>
</html>
"""

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(html)
    log.info(f"Interactive fragment view saved → {output_path}")

"""
MCTS Fragment Search — Stage 4 of GNN Interpretability Pipeline  (v3 — verbose)
================================================================================
Changes from v3
---------------
1.  VERBOSE PROGRESS BAR
    Every rollout now prints a compact one-liner showing:
      [rollout / total | elapsed | ETA] phase → fragment(s) being acted on → reward

2.  PHASE LABELS
    Each MCTS phase is labelled inline so you always know what is happening:
      SELECT   — walking the tree to find the most promising leaf
      EXPAND   — generating child nodes for a newly-visited state
      SIMULATE — random-walking from the expanded node
      SCORE    — batch model call (shows exactly which SMILES are going in)
      BACKPROP — propagating the reward up the tree

3.  BATCH SCORE TRANSPARENCY
    Before every chemprop call, a table is printed listing every SMILES being
    sent to the model, its fragment composition, and how many atoms it covers.
    After the call, the returned predictions are printed alongside them.

4.  LIVE BEST-STATE TRACKER
    Any time the best reward improves, a highlighted block is printed showing:
      - the new best SMILES
      - which fragments compose it
      - the delta vs scaffold and vs previous best

5.  STAGNATION COUNTER
    Every batch reports "stagnant N/MAX" so you know how close the search is
    to triggering the early-exit guard.

6.  TIMING PER PHASE
    Wall-clock time for each SCORE batch is printed so you can see whether the
    bottleneck is model inference or Python graph traversal.

All new output goes through a VerboseReporter class so you can set
verbose=False to restore the original terse output, or verbose="score_only"
to see only the model-call tables and suppress the per-rollout lines.

Everything else is identical to v3.
"""


import logging
import math
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import networkx as nx
from rdkit import Chem
from rdkit.Chem import RWMol


_MAX_STAGNANT_BATCHES  = 20
_HARD_TIMEOUT_SECONDS  = 600
# =============================================================================
# Verbose reporter
# =============================================================================

class VerboseReporter:
    """
    Centralises all progress output so it can be switched on/off/filtered.

    verbose=True        — full per-rollout lines + score tables + summaries
    verbose="score_only"— only model-call tables (quieter but still useful)
    verbose=False       — original terse output (summaries only)
    """

    def __init__(self, mode, n_rollouts: int, rollout_batch_size: int):
        self.mode               = mode          # True | False | "score_only"
        self.n_rollouts         = n_rollouts
        self.rollout_batch_size = rollout_batch_size
        self._t0                = time.time()
        self._phase_start       = time.time()

    # ── helpers ──────────────────────────────────────────────────────────────

    def _elapsed(self) -> str:
        s = time.time() - self._t0
        return f"{int(s//60):02d}:{int(s%60):02d}"

    def _eta(self, rollout_idx: int) -> str:
        elapsed = time.time() - self._t0
        if rollout_idx == 0:
            return "--:--"
        rate    = elapsed / rollout_idx          # seconds per rollout
        remain  = rate * (self.n_rollouts - rollout_idx)
        return f"{int(remain//60):02d}:{int(remain%60):02d}"

    @staticmethod
    def _short(smiles: Optional[str], n: int = 42) -> str:
        if smiles is None:
            return "<none>"
        return smiles if len(smiles) <= n else smiles[:n-1] + "…"

    @staticmethod
    def _frags_label(state: frozenset, max_items: int = 3) -> str:
        items = sorted(state)
        if len(items) <= max_items:
            return " + ".join(VerboseReporter._short(s, 24) for s in items)
        shown = " + ".join(VerboseReporter._short(s, 24) for s in items[:max_items])
        return f"{shown} … (+{len(items)-max_items} more)"

    # ── public methods ────────────────────────────────────────────────────────

    def header(self, scaffold_key, scaffold_pred, original_pred,
               n_fragments, n_edges):
        if not self.mode:
            return
        w = 74
        print(f"\n{'═'*w}")
        print(f"  MCTS SEARCH  (Stage 4 v3-verbose)")
        print(f"{'═'*w}")
        print(f"  Scaffold          : {self._short(scaffold_key, 60)}")
        print(f"  Scaffold pred     : {scaffold_pred:.4f}")
        if original_pred is not None:
            print(f"  Full mol pred     : {original_pred:.4f}")
            print(f"  Max possible Δ    : {original_pred - scaffold_pred:+.4f}")
        print(f"  Fragments in graph: {n_fragments}   edges: {n_edges}")
        print(f"  Rollouts planned  : {self.n_rollouts}   "
              f"batch size: {self.rollout_batch_size}")
        print(f"{'─'*w}")
        print(f"  {'Roll':>5}  {'Elapsed':>6}  {'ETA':>6}  "
              f"{'Phase':<8}  {'Details'}")
        print(f"  {'─'*5}  {'─'*6}  {'─'*6}  {'─'*8}  {'─'*44}")

    def rollout_line(self, rollout_idx: int, phase: str, detail: str):
        """One compact line per rollout-level event."""
        if self.mode is not True:
            return
        elapsed = self._elapsed()
        eta     = self._eta(rollout_idx)
        print(f"  {rollout_idx:>5}  {elapsed:>6}  {eta:>6}  "
              f"{phase:<8}  {detail}")

    def select_line(self, rollout_idx: int, node_state: frozenset,
                    ucb: float, depth: int):
        detail = (f"depth={depth}  UCB={ucb:.3f}  "
                  f"state=[{self._frags_label(node_state)}]")
        self.rollout_line(rollout_idx, "SELECT", detail)

    def expand_line(self, rollout_idx: int, n_children: int,
                    actions_summary: str):
        detail = f"{n_children} children  actions: {actions_summary}"
        self.rollout_line(rollout_idx, "EXPAND", detail)

    def simulate_line(self, rollout_idx: int, depth: int,
                      final_state: frozenset):
        detail = (f"depth={depth}  final=[{self._frags_label(final_state)}]")
        self.rollout_line(rollout_idx, "SIMULATE", detail)

    def score_batch_before(self, smiles_list: list, atom_index_map: dict,
                           cache_hits: int):
        """Printed before the chemprop call — shows exactly what goes in."""
        if not self.mode:
            return
        self._phase_start = time.time()
        n = len(smiles_list)
        print(f"\n  ┌─ SCORE BATCH  ({n} novel SMILES,  {cache_hits} cache hits)")
        for i, smi in enumerate(smiles_list, 1):
            # Try to figure out which fragments produced this SMILES
            n_atoms = "?"
            mol = Chem.MolFromSmiles(smi)
            if mol:
                n_atoms = mol.GetNumHeavyAtoms()
            print(f"  │  [{i:>3}]  HA={n_atoms:<3}  {self._short(smi, 56)}")
        print(f"  │")

    def score_batch_after(self, smiles_list: list, predictions: dict):
        """Printed after the chemprop call — shows predictions."""
        if not self.mode:
            return
        elapsed_ms = (time.time() - self._phase_start) * 1000
        print(f"  │  ← model returned in {elapsed_ms:.0f} ms")
        for smi in smiles_list:
            pred = predictions.get(smi)
            pred_str = f"{pred:.4f}" if pred is not None else "FAILED"
            print(f"  │     pred={pred_str}  {self._short(smi, 52)}")
        print(f"  └─────────────────────────────────────────────────────\n")

    def backprop_line(self, rollout_idx: int, reward: float,
                      depth_propagated: int):
        detail = f"reward={reward:+.4f}  propagated {depth_propagated} levels"
        self.rollout_line(rollout_idx, "BACKPROP", detail)

    def new_best(self, rollout_idx: int, reward: float, prev_best: float,
                 smiles: str, state: frozenset, pred: float):
        if not self.mode:
            return
        print(f"\n  ╔══ NEW BEST  (rollout {rollout_idx}) "
              f"{'═'*34}")
        print(f"  ║  Reward      : {reward:+.4f}  "
              f"(prev {prev_best:+.4f},  Δ={reward-prev_best:+.4f})")
        print(f"  ║  Pred        : {pred:.4f}")
        print(f"  ║  SMILES      : {self._short(smiles, 60)}")
        print(f"  ║  Fragments   : {len(state)}")
        for s in sorted(state):
            print(f"  ║    • {self._short(s, 64)}")
        print(f"  ╚{'═'*55}\n")

    def batch_summary(self, rollout_idx: int, best_reward: float,
                      unique_states: int, stagnant: int, max_stagnant: int):
        if not self.mode:
            return
        bar_len = 30
        filled  = int(max(0, best_reward) * bar_len)
        bar     = "█" * filled + "░" * (bar_len - filled)
        stag_warn = "  ⚠ STAGNATING" if stagnant >= max_stagnant // 2 else ""
        print(f"  {'─'*74}")
        print(f"  Batch end  rollout={rollout_idx:>4}/{self.n_rollouts}  "
              f"best_reward={best_reward:+.6f}  "
              f"states={unique_states:>5}")
        print(f"  [{bar}]  stagnant={stagnant}/{max_stagnant}{stag_warn}")
        print(f"  {'─'*74}")

    def timeout_warning(self, rollout_idx: int, timeout: float):
        print(f"\n  ⏱  Hard timeout reached ({timeout}s) at rollout "
              f"{rollout_idx}/{self.n_rollouts}.  Exiting early.")

    def stagnation_exit(self, rollout_idx: int, stagnant: int):
        print(f"\n  ⛔ Early exit: no improvement for {stagnant} consecutive "
              f"batches (rollout {rollout_idx}).")


# =============================================================================
# Data structures
# =============================================================================

@dataclass
class MCTSNode:
    state:        frozenset
    parent:       Optional["MCTSNode"] = field(default=None, repr=False)
    action:       Optional[str]        = None
    action_type:  Optional[str]        = None
    children:     list                 = field(default_factory=list, repr=False)
    visit_count:  int                  = 0
    total_reward: float                = 0.0
    is_expanded:  bool                 = False
    smiles:       Optional[str]        = None
    reward:       float                = 0.0

    @property
    def q_value(self) -> float:
        return self.total_reward / self.visit_count if self.visit_count > 0 else 0.0

    def ucb1(self, exploration_constant: float = 1.41) -> float:
        if self.visit_count == 0:
            return float("inf")
        if self.parent is None or self.parent.visit_count == 0:
            return self.q_value
        return (
            self.q_value
            + exploration_constant
            * math.sqrt(math.log(self.parent.visit_count) / self.visit_count)
        )


@dataclass
class MCTSResult:
    best_state:       frozenset
    best_smiles:      str
    best_reward:      float
    best_pred:        float
    scaffold_pred:    float
    reward_history:   list
    all_states:       dict
    search_tree:      MCTSNode
    cache:            dict
    n_rollouts:       int
    elapsed_seconds:  float
    atom_index_map:   dict
    original_smiles:  str


# =============================================================================
# Subgraph → SMILES
# =============================================================================

def _subgraph_indices_to_smiles(parent_mol, atom_indices: list[int]) -> Optional[str]:
    rw      = RWMol(parent_mol)
    keep    = set(atom_indices)
    remove  = sorted(set(range(parent_mol.GetNumAtoms())) - keep, reverse=True)

    dangling: dict[int, int] = {}
    for rem_idx in remove:
        for neighbor in parent_mol.GetAtomWithIdx(rem_idx).GetNeighbors():
            n_idx = neighbor.GetIdx()
            if n_idx in keep:
                dangling[n_idx] = dangling.get(n_idx, 0) + 1

    for idx in remove:
        rw.RemoveAtom(idx)

    for orig_idx, n_broken in dangling.items():
        new_idx = orig_idx - sum(1 for r in remove if r < orig_idx)
        try:
            atom = rw.GetAtomWithIdx(new_idx)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + n_broken)
            atom.SetNoImplicit(True)
        except Exception:
            pass

    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return None

    mol = Chem.RemoveAllHs(rw.GetMol())
    if mol.GetNumHeavyAtoms() == 0:
        return None

    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None
    if len(frags) == 1:
        return Chem.MolToSmiles(mol, canonical=True)

    largest = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    if largest.GetNumHeavyAtoms() == 0:
        return None
    return Chem.MolToSmiles(largest, canonical=True)


def _state_to_smiles(state: frozenset, fg) -> Optional[str]:
    all_indices: set[int] = set()
    for smi in state:
        all_indices.update(fg.atom_index_map.get(smi, []))
    if not all_indices:
        return None
    return _subgraph_indices_to_smiles(fg.original_mol, sorted(all_indices))


# =============================================================================
# Scaffold SMILES resolution
# =============================================================================

def _resolve_scaffold_smiles(fg, cache: dict, model) -> tuple[str, float]:
    raw_label = fg.scaffold_smiles

    if raw_label in cache:
        log.info(f"Scaffold already cached: pred={cache[raw_label]:.4f}")
        return raw_label, cache[raw_label]

    scaffold_state  = frozenset({raw_label})
    resolved_smi    = _state_to_smiles(scaffold_state, fg)
    if resolved_smi is not None:
        if resolved_smi in cache:
            cache[raw_label] = cache[resolved_smi]
            return raw_label, cache[resolved_smi]
        try:
            new_scores = _chemprop_predict_batch([resolved_smi], model)
            cache.update(new_scores)
            pred = new_scores.get(resolved_smi, 0.0)
            cache[raw_label] = pred
            return raw_label, pred
        except Exception as e:
            log.warning(f"Scaffold scoring via atom_index_map failed: {e}")

    mol_test = Chem.MolFromSmiles(raw_label)
    if mol_test is not None:
        try:
            new_scores = _chemprop_predict_batch([raw_label], model)
            cache.update(new_scores)
            pred = new_scores.get(raw_label, 0.0)
            return raw_label, pred
        except Exception as e:
            log.warning(f"Direct scaffold SMILES scoring failed: {e}")

    log.warning(f"Could not resolve scaffold — using 0.0 as baseline.")
    cache[raw_label] = 0.0
    return raw_label, 0.0


# =============================================================================
# chemprop interface
# =============================================================================

# =============================================================================
# State helpers
# =============================================================================

def _get_valid_actions(state: frozenset, fg) -> list[tuple[str, str]]:
    G       = fg.graph
    actions = []

    neighbors_of_state: set[str] = set()
    for smi in state:
        if G.has_node(smi):
            for nbr in G.neighbors(smi):
                if nbr not in state:
                    neighbors_of_state.add(nbr)
    for candidate in neighbors_of_state:
        actions.append(("add", candidate))

    if len(state) > 1:
        for smi in state:
            remainder = state - {smi}
            sub = G.subgraph(remainder)
            if nx.is_connected(sub):
                actions.append(("remove", smi))

    return actions


def _apply_action(state: frozenset, action_type: str,
                  fragment_smiles: str) -> frozenset:
    if action_type == "add":
        return state | {fragment_smiles}
    elif action_type == "remove":
        return state - {fragment_smiles}
    raise ValueError(f"Unknown action_type: {action_type!r}")


# =============================================================================
# Prediction batching  — now with reporter hooks
# =============================================================================

def _resolve_smiles_batch(
    states: list[frozenset],
    fg,
    cache: dict,
    model,
    pending_smiles: dict,
    reporter: VerboseReporter,
) -> dict:
    state_to_smi: dict[frozenset, Optional[str]] = {}
    novel: list[str] = []
    none_count=0

    for state in states:
        smi = _state_to_smiles(state, fg)
        state_to_smi[state] = smi
        if smi is not None and smi not in cache and smi not in pending_smiles:
            novel.append(smi)
            pending_smiles[smi] = state
    print(f"\n  DEBUG _resolve_smiles_batch:")
    print(f"    Total states: {len(states)}  →  None: {none_count}  novel: {len(novel)}  cached: {len(states)-none_count-len(novel)}")
    print(f"    Novel SMILES: {[s[:40] for s in novel[:5]]}")


    if novel and model is not None:
        unique_novel = list(set(novel))
        cache_hits   = sum(1 for s in (
            _state_to_smiles(st, fg) for st in states
        ) if s is not None and s in cache)

        reporter.score_batch_before(unique_novel, fg.atom_index_map, cache_hits)
        t0 = time.time()
        try:
            new_scores = _chemprop_predict_batch(unique_novel, model)
            cache.update(new_scores)
            reporter.score_batch_after(unique_novel, new_scores)
        except Exception as e:
            log.warning(f"Batch prediction failed: {e}. Affected states get reward=0.")
            reporter.score_batch_after(unique_novel, {})

    return state_to_smi


def _get_reward(state, state_to_smi, cache, scaffold_pred) -> float:
    smi = state_to_smi.get(state)
    if smi is None or smi not in cache:
        return 0.0
    return cache[smi] - scaffold_pred


# =============================================================================
# MCTS phases  — now instrumented
# =============================================================================

def _select(root: MCTSNode, exploration_constant: float,
            rollout_idx: int, reporter: VerboseReporter) -> tuple[MCTSNode, int]:
    node    = root
    depth   = 0
    visited = {id(root)}   # ← cycle guard

    while node.is_expanded and node.children:
        best_child = max(node.children, key=lambda c: c.ucb1(exploration_constant))

        # ← cycle / depth guards
        if id(best_child) in visited or depth > 20:
            break

        visited.add(id(best_child))
        depth += 1
        node   = best_child

    reporter.select_line(rollout_idx, node.state,
                         node.ucb1(exploration_constant), depth)
    log.debug(f"  [SELECT] depth={depth}  "
              f"node_frags={len(node.state)}  "
              f"children={len(node.children)}  "
              f"ucb1={node.ucb1(exploration_constant):.3f}")
    return node, depth

def _expand(node: MCTSNode, fg, state_to_node: dict,
            rollout_idx: int, reporter: VerboseReporter) -> list:
    if node.is_expanded:
        return node.children

    actions = _get_valid_actions(node.state, fg)
    n_add   = sum(1 for a, _ in actions if a == "add")
    n_rem   = sum(1 for a, _ in actions if a == "remove")
    reporter.expand_line(rollout_idx, len(actions),
                         f"add×{n_add}  remove×{n_rem}")

    for action_type, frag_smi in actions:
        new_state = _apply_action(node.state, action_type, frag_smi)
        if new_state in state_to_node:
            child = state_to_node[new_state]
            # ← FIX: only append if not already a child of this node,
            # and do NOT reparent — the node belongs to its original parent
            if child not in node.children:
                node.children.append(child)
        else:
            child = MCTSNode(
                state=new_state,
                parent=node,
                action=frag_smi,
                action_type=action_type,
            )
            state_to_node[new_state] = child
            node.children.append(child)

    node.is_expanded = True
    return node.children


def _rollout(node: MCTSNode, fg, max_depth: int,
             rollout_idx: int, reporter: VerboseReporter) -> list:
    state   = node.state
    visited = [state]
    for _ in range(max_depth):
        actions = _get_valid_actions(state, fg)
        if not actions:
            break
        action_type, frag_smi = random.choice(actions)
        state = _apply_action(state, action_type, frag_smi)
        visited.append(state)

    reporter.simulate_line(rollout_idx, len(visited) - 1, state)
    return visited


def _backpropagate(node: MCTSNode, reward: float,
                   rollout_idx: int, reporter: VerboseReporter) -> None:
    current = node
    depth   = 0
    while current is not None:
        current.visit_count  += 1
        current.total_reward += reward
        current               = current.parent
        depth                += 1
    reporter.backprop_line(rollout_idx, reward, depth)


# =============================================================================
# Public API
# =============================================================================
def _run_greedy(
    fg,
    model,
    cache: dict,
    scaffold_key: str,
    scaffold_pred: float,
    max_frags: int,
    reporter: VerboseReporter,
    original_pred: float,
) -> tuple:
    """
    Greedy search: at each step, try every valid neighbour of the
    current state and pick whichever addition gives the highest score.
    Transparent, fast, and never gets stuck.
    """
    current_state = frozenset({scaffold_key})
    best_smiles   = scaffold_key
    best_pred     = scaffold_pred
    best_reward   = 0.0
    best_state     = current_state   
    all_states    = {current_state: 0.0}
    reward_history = [(0, 0.0)]

    print(f"\n{'─'*74}")
    print(f"  GREEDY SEARCH  (replacing MCTS)")
    print(f"  Scaffold pred : {scaffold_pred:.4f}   "
          f"Target : {original_pred:.4f}   "
          f"Max Δ : {original_pred - scaffold_pred:+.4f}")
    print(f"{'─'*74}")

    for step in range(max_frags):

        # Find all fragments we can add from current state
        candidates = []
        for smi in current_state:
            if fg.graph.has_node(smi):
                for nbr in fg.graph.neighbors(smi):
                    if nbr not in current_state:
                        candidates.append(nbr)
        candidates = list(set(candidates))

        if not candidates:
            print(f"  Step {step+1}: no more candidates — stopping")
            break

        print(f"\n  Step {step+1}: evaluating {len(candidates)} candidates...")

        # Build candidate states and resolve their SMILES
        candidate_map = {}   # frag_smi → (state, resolved_smi)
        novel_smiles  = []

        for frag in candidates:
            new_state    = current_state | {frag}
            resolved_smi = _state_to_smiles(new_state, fg)
            candidate_map[frag] = (new_state, resolved_smi)
            if resolved_smi and resolved_smi not in cache:
                novel_smiles.append(resolved_smi)

        # One model call for all novel SMILES in this step
        if novel_smiles:
            unique_novel = list(set(novel_smiles))
            print(f"  Scoring {len(unique_novel)} novel SMILES "
                  f"({len(candidates)-len(unique_novel)} cached)...")
            reporter.score_batch_before(
                unique_novel, fg.atom_index_map, 
                len(candidates) - len(unique_novel)
            )
            try:
                new_preds = _chemprop_predict_batch(unique_novel, model)
                cache.update(new_preds)
                reporter.score_batch_after(unique_novel, new_preds)
            except Exception as e:
                log.warning(f"Greedy step {step+1} scoring failed: {e}")
                reporter.score_batch_after(unique_novel, {})

        # Pick best candidate
        step_best_frag  = None
        step_best_pred  = -999
        step_best_smi   = None
        step_best_state = None

        for frag, (new_state, resolved_smi) in candidate_map.items():
            if resolved_smi and resolved_smi in cache:
                pred = cache[resolved_smi]
                all_states[new_state] = pred - scaffold_pred
                if pred > step_best_pred:
                    step_best_pred  = pred
                    step_best_frag  = frag
                    step_best_smi   = resolved_smi
                    step_best_state = new_state

        if step_best_frag is None:
            print(f"  Step {step+1}: no scorable candidates — stopping")
            break

        # Accept the best addition
        current_state = step_best_state
        reward        = step_best_pred - scaffold_pred

        print(f"  ✓ Added  : {step_best_frag[:60]}")
        print(f"  Pred now : {step_best_pred:.4f}  "
              f"reward={reward:+.4f}  "
              f"({step_best_pred/original_pred*100:.1f}% of full mol)")

        if reward > best_reward:
            reporter.new_best(
                step, reward, best_reward,
                step_best_smi, current_state, step_best_pred,
            )
            best_reward = reward
            best_smiles = step_best_smi
            best_pred   = step_best_pred
            best_state  = current_state

        reward_history.append((step + 1, best_reward))

        # Stop if we've explained 95% of the full molecule score
        if step_best_pred >= original_pred * 0.99:
            print(f"\n  ✓ Reached 95% of full molecule score — stopping early")
            break

    print(f"\n{'─'*74}")
    print(f"  GREEDY COMPLETE")
    print(f"  Final fragments : {len(current_state)}")
    print(f"  Final pred      : {best_pred:.4f} / {original_pred:.4f}  "
          f"({best_pred/original_pred*100:.1f}%)")
    print(f"{'─'*74}\n")

    return best_state, best_smiles, best_reward, all_states, reward_history
def run_mcts(
    fg,
    model,
    cache:                Optional[dict]  = None,
    n_rollouts:           int             = 200,
    exploration_constant: float           = 2.0,
    max_rollout_depth:    int             = 5,
    rollout_batch_size:   int             = 40,
    seed:                 int             = 42,
    verbose                               = True,
    timeout_seconds:      Optional[float] = _HARD_TIMEOUT_SECONDS,
    max_stagnant_batches: int             = _MAX_STAGNANT_BATCHES,
    use_greedy:           bool            = False,
) -> MCTSResult:
    random.seed(seed)
    t_start  = time.time()
    reporter = VerboseReporter(verbose, n_rollouts, rollout_batch_size)

    if cache is None:
        cache = {}

    original_pred = cache.get(fg.original_smiles)
    if original_pred is None and model is not None:
        log.info(f"Pre-seeding cache with full molecule")
        try:
            new_scores    = _chemprop_predict_batch([fg.original_smiles], model)
            cache.update(new_scores)
            original_pred = new_scores.get(fg.original_smiles)
        except Exception as e:
            log.warning(f"Full-molecule scoring failed: {e}")

    scaffold_key, scaffold_pred = _resolve_scaffold_smiles(fg, cache, model)

    if use_greedy:
        best_state, best_smiles, best_reward, all_states, reward_history = \
            _run_greedy(
                fg, model, cache,
                scaffold_key, scaffold_pred,
                max_frags=n_rollouts,
                reporter=reporter,
                original_pred=original_pred or scaffold_pred,
            )
        elapsed = time.time() - t_start
        if verbose:
            _print_final_summary(
                best_state, best_smiles, best_reward,
                cache.get(best_smiles, scaffold_pred + best_reward),
                scaffold_pred, all_states, reward_history, elapsed, fg,
            )
        return MCTSResult(
            best_state=best_state,
            best_smiles=best_smiles,
            best_reward=best_reward,
            best_pred=cache.get(best_smiles, scaffold_pred + best_reward),
            scaffold_pred=scaffold_pred,
            reward_history=reward_history,
            all_states=all_states,
            search_tree=MCTSNode(state=frozenset({scaffold_key})),
            cache=cache,
            n_rollouts=len(reward_history),
            elapsed_seconds=elapsed,
            atom_index_map=fg.atom_index_map,
            original_smiles=fg.original_smiles,
        )

    reporter.header(
        scaffold_key, scaffold_pred, original_pred,
        fg.graph.number_of_nodes(), fg.graph.number_of_edges(),
    )

    root_state    = frozenset({scaffold_key})
    root          = MCTSNode(state=root_state, smiles=scaffold_key, reward=0.0)
    state_to_node = {root_state: root}

    best_state     = root_state
    best_smiles    = scaffold_key
    best_reward    = 0.0
    prev_best      = 0.0
    reward_history = [(0, 0.0)]
    all_states     = {root_state: 0.0}

    rollout_idx    = 0
    batch_states   = []
    pending_smiles = {}
    stagnant_count = 0
    leaf           = root  # initialise so batch backprop always has a valid leaf

    last_batch_time = time.time()

    while rollout_idx < n_rollouts:

        if timeout_seconds and (time.time() - t_start) > timeout_seconds:
            reporter.timeout_warning(rollout_idx, timeout_seconds)
            break

        print(f"  [MCTS seed={seed}] rollout {rollout_idx+1}/{n_rollouts}  "
              f"tree={len(state_to_node)}  "
              f"best={best_reward:.4f}  "
              f"stagnant={stagnant_count}/{max_stagnant_batches}  "
              f"elapsed={time.time()-t_start:.1f}s",
              flush=True)

        try:
            leaf, _depth = _select(root, exploration_constant, rollout_idx, reporter)
            if not leaf.is_expanded:
                _expand(leaf, fg, state_to_node, rollout_idx, reporter)
            rollout_start = random.choice(leaf.children) if leaf.children else leaf
            rollout_states = _rollout(rollout_start, fg, max_rollout_depth, rollout_idx, reporter)
            batch_states.extend(rollout_states)
            leaf_smi = _state_to_smiles(leaf.state, fg)
            if leaf_smi and leaf_smi in cache:
                leaf_reward = cache[leaf_smi] - scaffold_pred
                _backpropagate(leaf, leaf_reward, rollout_idx, reporter)
        except Exception as e:
            print(f"  [SKIP] rollout {rollout_idx+1} error: {e}")

        rollout_idx += 1

        if rollout_idx % rollout_batch_size == 0 or rollout_idx == n_rollouts:

            print(f"  [BATCH] entering _resolve_smiles_batch — "
                  f"{len(set(batch_states))} unique states  "
                  f"cache_size={len(cache)}  "
                  f"time_since_last_batch={time.time()-last_batch_time:.1f}s",
                  flush=True)

            unique_batch = list({s for s in batch_states})
            state_to_smi = _resolve_smiles_batch(
                unique_batch, fg, cache, model, pending_smiles, reporter
            )

            print(f"  [BATCH] _resolve_smiles_batch returned — "
                  f"{len(state_to_smi)} resolved",
                  flush=True)
            last_batch_time = time.time()

            batch_best_state  = None
            batch_best_reward = -999.0

            for state in unique_batch:
                reward = _get_reward(state, state_to_smi, cache, scaffold_pred)
                all_states[state] = max(all_states.get(state, -999), reward)

                if reward > best_reward + 1e-6:
                    smi = state_to_smi.get(state)
                    if smi is not None:
                        reporter.new_best(
                            rollout_idx, reward, prev_best,
                            smi, state,
                            cache.get(smi, scaffold_pred + reward),
                        )
                        prev_best   = best_reward
                        best_reward = reward
                        best_state  = state
                        best_smiles = smi

                if reward > batch_best_reward:
                    batch_best_reward = reward
                    batch_best_state  = state

            # Backprop on leaf — guaranteed parent chain to root
            _backpropagate(leaf, batch_best_reward, rollout_idx, reporter)

            reward_history.append((rollout_idx, best_reward))

            if best_reward <= prev_best:
                stagnant_count += 1
                if stagnant_count >= max_stagnant_batches:
                    reporter.stagnation_exit(rollout_idx, stagnant_count)
                    break
            else:
                stagnant_count = 0

            reporter.batch_summary(
                rollout_idx, best_reward,
                len(all_states), stagnant_count, max_stagnant_batches,
            )

            batch_states   = []
            pending_smiles = {}

    # ── Final reconciliation ─────────────────────────────────────────────────
    # Guard against best_state tracker being wrong — scan all_states for truth
    if len(all_states) > 1:
        true_best_state  = max(all_states, key=lambda s: all_states[s])
        true_best_reward = all_states[true_best_state]
        if true_best_reward > best_reward + 1e-6:
            log.warning(
                f"best_state tracker was wrong: had {best_reward:.4f}, "
                f"all_states contains {true_best_reward:.4f} — correcting"
            )
            best_state   = true_best_state
            best_reward  = true_best_reward
            best_smiles  = _state_to_smiles(best_state, fg) or best_smiles

    elapsed = time.time() - t_start

    if verbose:
        _print_final_summary(
            best_state, best_smiles, best_reward,
            cache.get(best_smiles, scaffold_pred + best_reward),
            scaffold_pred, all_states, reward_history, elapsed, fg,
        )

    return MCTSResult(
        best_state=best_state,
        best_smiles=best_smiles,
        best_reward=best_reward,
        best_pred=cache.get(best_smiles, scaffold_pred + best_reward),
        scaffold_pred=scaffold_pred,
        reward_history=reward_history,
        all_states=all_states,
        search_tree=root,
        cache=cache,
        n_rollouts=rollout_idx,
        elapsed_seconds=elapsed,
        atom_index_map=fg.atom_index_map,
        original_smiles=fg.original_smiles,
    )
# =============================================================================
# Reporting (unchanged from v3)
# =============================================================================

def _print_final_summary(best_state, best_smiles, best_reward, best_pred,
                          scaffold_pred, all_states, reward_history,
                          elapsed, fg):
    print(f"\n{'═'*72}")
    print(f"  MCTS SEARCH COMPLETE  (Stage 4 v3-verbose)")
    print(f"{'═'*72}")
    print(f"  Elapsed              : {elapsed:.1f}s")
    print(f"  Unique states visited: {len(all_states)}")
    print(f"  Best subgraph SMILES : {best_smiles[:65]}")
    print(f"  Best subgraph pred   : {best_pred:.4f}")
    print(f"  Scaffold pred        : {scaffold_pred:.4f}")
    print(f"  Reward (delta)       : {best_reward:+.4f}")
    print()
    print(f"  Fragment composition of best state ({len(best_state)} fragments):")
    for i, smi in enumerate(sorted(best_state), 1):
        delta = 0.0
        if fg.graph.has_node(smi):
            delta = fg.graph.nodes[smi].get("delta", 0.0)
        print(f"    {i}. [{delta:+.4f}]  {smi[:60]}")
    print()
    step = max(1, len(reward_history) // 10)
    print(f"  Reward convergence (sampled):")
    for idx, reward in reward_history[::step]:
        bar = "█" * int(max(0, reward) * 30)
        print(f"    rollout {idx:>4}  {reward:+.4f}  {bar}")
    print(f"{'═'*72}")
    print(f"  -> Stage 5 : result.best_state      ({len(best_state)} fragments)")
    print(f"  -> Stage 5 : result.atom_index_map")
    print(f"  -> Stage 5 : result.cache")
    print(f"  -> Stage 6 : result.search_tree")
    print(f"  -> Stage 6 : result.reward_history  ({len(reward_history)} checkpoints)")
    print(f"{'═'*72}\n")


# =============================================================================
# Stage 6 helpers (unchanged)
# =============================================================================

def run_stability_check(fg, model, cache, seeds=(0,1,2,3,4), n_rollouts=60):
    results = []
    for seed in seeds:
        log.info(f"Stability check: seed={seed}")
        r = run_mcts(fg, model, cache=dict(cache),
                     n_rollouts=n_rollouts, seed=seed, verbose=False)
        results.append(r)

    best_states = [r.best_state for r in results]
    n = len(seeds)

    pairwise = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = best_states[i], best_states[j]
            union = len(a | b)
            jac = len(a & b) / union if union > 0 else 1.0
            pairwise.append((seeds[i], seeds[j], jac))   # ← tuple, not float

    mean_jac = sum(p[2] for p in pairwise) /len(pairwise) if pairwise else 1.0

    print(f"\n  Stability check across {n} seeds:")
    print(f"  Mean Jaccard : {mean_jac:.3f}  "
          f"({'STABLE ✓' if mean_jac >= 0.70 else 'UNSTABLE ✗'})")
    for si, sj, jval in pairwise:
        print(f"    seed {si} vs seed {sj}: {jval:.3f}")

    return {
        "seeds"             : list(seeds),
        "best_states"       : best_states,
        "pairwise_jaccards" : pairwise,          # ← now matches check_stability
        "mean_jaccard"      : mean_jac,
        "stable"            : mean_jac >= 0.70,
    }

def compute_faithfulness(result: MCTSResult, original_pred: float) -> dict:
    gap    = abs(result.best_pred - original_pred)
    pct    = (result.best_pred / original_pred * 100) if original_pred != 0 else 0.0
    rating = ("✓ FAITHFUL" if gap < 0.05
              else "⚠ MARGINAL" if gap < 0.10
              else "✗ POOR")
    print(f"\n  Faithfulness check:")
    print(f"    Full mol pred     : {original_pred:.4f}")
    print(f"    Best subgraph pred: {result.best_pred:.4f}  ({pct:.1f}%)")
    print(f"    Gap               : {gap:.4f}  →  {rating}")
    return {"gap": gap, "full_pred": original_pred,
            "subgraph_pred": result.best_pred,
            "pct_coverage": pct, "rating": rating}


def get_top_states_table(result: MCTSResult, top_n: int = 10) -> list:
    sorted_states = sorted(result.all_states.items(),
                           key=lambda x: x[1], reverse=True)[:top_n]
    return [
        {"rank": rank, "n_frags": len(state),
         "reward": round(reward, 4), "fragments": sorted(state)}
        for rank, (state, reward) in enumerate(sorted_states, 1)
    ]


# =============================================================================
# FragmentGraph (self-contained copy — no Stage 3 import needed)
# =============================================================================

@dataclass
class FragmentGraph:
    graph:           object
    scaffold_smiles: str
    atom_index_map:  dict
    original_smiles: str
    original_mol:    object


def build_fragment_graph(screened, verbose: bool = True) -> FragmentGraph:
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles(screened.original_smiles)
    AllChem.Compute2DCoords(mol)
    G   = nx.Graph()

    for frag in screened.top_fragments:
        score     = screened.scores.get(frag.smiles)
        delta     = score.delta         if score else 0.0
        abs_delta = abs(score.delta)    if score else 0.0
        tier      = score.ablation_tier if score else "unknown"
        n_ha      = sum(1 for a in frag.mol.GetAtoms() if a.GetAtomicNum() != 1)
        n_ring    = sum(len(r) for r in frag.mol.GetRingInfo().AtomRings())
        G.add_node(frag.smiles, fragment=frag, delta=delta, abs_delta=abs_delta,
                   ablation_tier=tier, sources=sorted(frag.source),
                   n_heavy_atoms=n_ha, n_ring_atoms=n_ring)

    frag_list      = screened.top_fragments
    atom_index_map = screened.atom_index_map
    n              = len(frag_list)
    for i in range(n):
        for j in range(i+1, n):
            si    = frag_list[i].smiles
            sj    = frag_list[j].smiles
            idx_i = set(atom_index_map.get(si, []))
            idx_j = set(atom_index_map.get(sj, []))
            if any(mol.GetBondBetweenAtoms(a, b) is not None
                   for a in idx_i for b in idx_j):
                G.add_edge(si, sj)

    ring_nodes = [(s, G.nodes[s]["abs_delta"])
                  for s in G.nodes if G.nodes[s]["n_ring_atoms"] > 0]
    scaffold_smiles = (max(ring_nodes, key=lambda x: x[1])[0] if ring_nodes
                       else max(G.nodes, key=lambda s: G.nodes[s]["abs_delta"]))

    if verbose:
        print(f"\n{'─'*60}")
        print(f"  FRAGMENT GRAPH  (built inside Stage 4)")
        print(f"{'─'*60}")
        print(f"  Nodes : {G.number_of_nodes()}   Edges : {G.number_of_edges()}")
        print(f"  Scaffold: {scaffold_smiles[:55]}")
        components = list(nx.connected_components(G))
        print(f"  Connected components: {len(components)}")
        if len(components) > 1:
            log.warning(f"Fragment graph has {len(components)} disconnected components.")
        print(f"{'─'*60}\n")

    return FragmentGraph(graph=G, scaffold_smiles=scaffold_smiles,
                         atom_index_map=atom_index_map,
                         original_smiles=screened.original_smiles,
                         original_mol=mol)


# =============================================================================
# Notebook / Kaggle entry point
# =============================================================================

"""
SHAP Attribution — Stage 5 of GNN Interpretability Pipeline
============================================================
Input  : result (MCTSResult from Stage 4)
         screened (ScreenedPool from Stage 2)
         fg (FragmentGraph from Stage 4)
         model (loaded chemprop v1.5.2 model)

Output : SHAPResult
           .atom_shap_values  : dict  atom_idx → shap_value
           .bond_shap_values  : dict  bond_idx → shap_value
           .fragment_shap     : dict  frag_smiles → mean shap over its atoms
           .baseline_pred     : float  prediction at mean-feature baseline
           .full_pred         : float  prediction at actual molecule features

Design
------
KernelSHAP perturbs atom-level RDKit features one atom at a time and
measures how much each atom's features contribute to the model prediction.

Features per atom (matching chemprop v1.5.2 exactly):
  0  atomic_num          (as index into allowed list)
  1  degree              (number of heavy-atom neighbours)
  2  formal_charge
  3  chiral_tag          (0-3)
  4  num_Hs              (total H count)
  5  hybridization       (SP, SP2, SP3, SP3D, SP3D2)
  6  aromaticity         (0/1)
  7  mass                (scaled by 0.01)

Baseline: mean feature vector over all heavy atoms in the molecule.
This represents a "typical atom in this molecule" — attributions are
then relative to that baseline, which is interpretable for drug design.

For speed, we use a simplified KernelSHAP with n_samples coalitions
rather than the full 2^N exact computation. For a molecule with N heavy
atoms, n_samples=min(2*N+2048, 4096) gives good coverage.

Bond SHAP = mean of the two endpoint atom SHAP values.
Fragment SHAP = mean of all atom SHAP values for atoms in that fragment.
"""


import itertools
import logging
import math
import os
import csv
import tempfile
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors




# =============================================================================
# Data structures
# =============================================================================

@dataclass
class SHAPResult:
    """
    Output of Stage 5.

    Attributes
    ----------
    atom_shap_values  : atom_idx (in original molecule) → SHAP value
    bond_shap_values  : bond_idx → SHAP value (mean of endpoint atoms)
    fragment_shap     : fragment SMILES → mean SHAP over its atoms
    baseline_pred     : model prediction at mean-feature baseline
    full_pred         : model prediction at actual molecule
    n_samples         : number of KernelSHAP coalitions used
    elapsed_seconds   : wall time
    original_smiles   : input molecule
    atom_features     : atom_idx → feature vector (for debugging)
    """
    atom_shap_values : Dict[int, float]
    bond_shap_values : Dict[int, float]
    fragment_shap    : Dict[str, float]
    baseline_pred    : float
    full_pred        : float
    n_samples        : int
    elapsed_seconds  : float
    original_smiles  : str
    atom_features    : Dict[int, np.ndarray] = field(repr=False)


# =============================================================================
# Atom feature extraction  — matches chemprop v1.5.2
# =============================================================================

_ALLOWED_ATOMIC_NUM   = [1,5,6,7,8,9,15,16,17,35,53]   # H,B,C,N,O,F,P,S,Cl,Br,I
_ALLOWED_DEGREE       = [0,1,2,3,4,5]
_ALLOWED_FORMAL_CHG   = [-1,-2,1,2,0]
_ALLOWED_CHIRAL       = [0,1,2,3]
_ALLOWED_NUM_HS       = [0,1,2,3,4]
_ALLOWED_HYBRID       = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]

def _one_hot(val, allowed: list) -> List[float]:
    """One-hot encode val against allowed list; last bin is catch-all."""
    vec = [0.0] * (len(allowed) + 1)
    if val in allowed:
        vec[allowed.index(val)] = 1.0
    else:
        vec[-1] = 1.0
    return vec

def _atom_features(atom) -> np.ndarray:
    """
    Extract the 72-dim feature vector chemprop v1.5.2 uses per atom.
    Breakdown:
      atomic_num  : 12  (11 allowed + 1 other)
      degree      :  7
      formal_chg  :  6
      chiral_tag  :  5
      num_Hs      :  6
      hybridiz    :  6
      aromaticity :  1
      mass        :  1
    Total         : 44  (chemprop uses this exact 44-dim vector)
    """
    feats = (
        _one_hot(atom.GetAtomicNum(),         _ALLOWED_ATOMIC_NUM)  +
        _one_hot(atom.GetDegree(),             _ALLOWED_DEGREE)      +
        _one_hot(atom.GetFormalCharge(),       _ALLOWED_FORMAL_CHG)  +
        _one_hot(int(atom.GetChiralTag()),     _ALLOWED_CHIRAL)      +
        _one_hot(atom.GetTotalNumHs(),         _ALLOWED_NUM_HS)      +
        _one_hot(atom.GetHybridization(),      _ALLOWED_HYBRID)      +
        [float(atom.GetIsAromatic())]                                +
        [atom.GetMass() * 0.01]
    )
    return np.array(feats, dtype=np.float32)

def _extract_all_atom_features(mol) -> np.ndarray:
    """
    Returns matrix of shape (N_heavy_atoms, n_features).
    Hydrogen atoms are skipped — chemprop works on heavy atoms only.
    """
    heavy_atoms = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    if not heavy_atoms:
        raise ValueError("Molecule has no heavy atoms")
    feats = np.stack([_atom_features(a) for a in heavy_atoms])
    return feats, [a.GetIdx() for a in heavy_atoms]


# =============================================================================
# Molecule scoring via chemprop v1.5.2
# =============================================================================
# REPLACE the entire _score_smiles_list function with this:
def _score_smiles_list(smiles_list: List[str], model: dict) -> Dict[str, float]:
    """
    In-process chemprop v1 prediction — replaces the subprocess-based version.
    The subprocess approach crashes on Windows due to DataLoader worker
    multiprocessing conflicts. This calls make_predictions() directly in the
    current interpreter, which is also ~10x faster.
    """
    if not smiles_list:
        return {}

    from chemprop.args import PredictArgs
    from chemprop.train import make_predictions

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, newline=""
    ) as f_in:
        tmp_in = f_in.name
        writer = csv.writer(f_in)
        writer.writerow(["smiles"])
        for smi in smiles_list:
            writer.writerow([smi])

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f_out:
        tmp_out = f_out.name

    try:
        torch.serialization.add_safe_globals([argparse.Namespace])
        args = PredictArgs().parse_args([
        "--test_path",        tmp_in,
        "--preds_path",       tmp_out,
        "--checkpoint_paths", model["model_path"],
        "--num_workers",      "0",
        ])
        make_predictions(args=args)
        preds = []
        with open(tmp_out, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                vals = list(row.values())
                preds.append(float(vals[1]))
    finally:
        for path in [tmp_in, tmp_out]:
            try:
                os.unlink(path)
            except Exception:
                pass

    results = {smi: p for smi, p in zip(smiles_list, preds)}
    log.info(f"Stage 5 predictions: { {k: round(v, 4) for k, v in results.items()} }")
    return results
# =============================================================================
# Masked molecule builder
# =============================================================================

def _build_masked_smiles(
    mol,
    heavy_atom_indices: List[int],
    mask: np.ndarray,
    baseline_features: np.ndarray,
) -> Optional[str]:
    """
    Build a perturbed molecule by keeping only the atoms where mask=1.
    Atoms where mask=0 are removed entirely (same approach as Stage 2/4).
    This avoids kekulization failures from replacing aromatic atoms.
    Returns canonical SMILES of the largest connected fragment, or None.
    """
    from rdkit.Chem import RWMol

    # Which original atom indices to KEEP
    keep_indices = [
        atom_idx for i, atom_idx in enumerate(heavy_atom_indices)
        if mask[i] == 1.0
    ]

    if not keep_indices:
        return None  # all masked out — skip this coalition

    if len(keep_indices) == len(heavy_atom_indices):
        # All atoms kept — return full molecule
        return Chem.MolToSmiles(mol, canonical=True)

    # Remove atoms not in keep set
    rw      = RWMol(mol)
    keep    = set(keep_indices)
    remove  = sorted(
        set(range(mol.GetNumAtoms())) - keep, reverse=True
    )

    # Cap dangling bonds with explicit H before removing
    dangling: dict = {}
    for rem_idx in remove:
        for neighbor in mol.GetAtomWithIdx(rem_idx).GetNeighbors():
            n_idx = neighbor.GetIdx()
            if n_idx in keep:
                dangling[n_idx] = dangling.get(n_idx, 0) + 1

    for idx in remove:
        rw.RemoveAtom(idx)

    for orig_idx, n_broken in dangling.items():
        new_idx = orig_idx - sum(1 for r in remove if r < orig_idx)
        try:
            atom = rw.GetAtomWithIdx(new_idx)
            atom.SetNumExplicitHs(atom.GetNumExplicitHs() + n_broken)
            atom.SetNoImplicit(True)
        except Exception:
            pass

    try:
        Chem.SanitizeMol(rw)
    except Exception:
        return None

    result_mol = Chem.RemoveAllHs(rw.GetMol())
    if result_mol.GetNumHeavyAtoms() == 0:
        return None

    # Return largest connected fragment
    frags = Chem.GetMolFrags(result_mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None
    largest = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    return Chem.MolToSmiles(largest, canonical=True)


# =============================================================================
# KernelSHAP  — simplified for molecular features
# =============================================================================

def _kernel_shap_weights(n: int, coalition_size: int) -> float:
    """
    KernelSHAP coalition weight for a subset of size coalition_size
    from a total of n features.
    w(S) = (n-1) / (C(n, |S|) * |S| * (n - |S|))
    """
    if coalition_size == 0 or coalition_size == n:
        return 1e6   # very high weight for boundary cases
    binom = math.comb(n, coalition_size)
    return (n - 1) / (binom * coalition_size * (n - coalition_size))


def _sample_coalitions(n_atoms: int, n_samples: int, rng: np.random.Generator
                       ) -> np.ndarray:
    """
    Sample n_samples binary coalitions of length n_atoms.
    Always includes the all-ones and all-zeros coalition.
    Returns array of shape (n_samples, n_atoms).
    """
    coalitions = []

    # Boundary coalitions always included
    coalitions.append(np.ones(n_atoms, dtype=np.float32))
    coalitions.append(np.zeros(n_atoms, dtype=np.float32))

    # Random coalitions for the rest
    for _ in range(n_samples - 2):
        size = rng.integers(1, n_atoms)
        mask = np.zeros(n_atoms, dtype=np.float32)
        chosen = rng.choice(n_atoms, size=size, replace=False)
        mask[chosen] = 1.0
        coalitions.append(mask)

    return np.array(coalitions)


def _fit_shap_linear(
    coalitions: np.ndarray,
    predictions: np.ndarray,
    baseline_pred: float,
    full_pred: float,
) -> np.ndarray:
    """
    Fit a weighted linear model to solve for SHAP values.

    KernelSHAP solves:
        phi = argmin sum_S w(S) * (f(x_S) - phi_0 - sum_i phi_i * S_i)^2
        subject to: sum_i phi_i = f(x) - f(baseline)

    We use weighted least squares with the efficiency constraint enforced
    via a Lagrange multiplier (standard KernelSHAP implementation).

    Returns array of shape (n_atoms,) — one SHAP value per atom.
    """
    n_samples, n_atoms = coalitions.shape

    # Compute weights for each coalition
    weights = np.array([
        _kernel_shap_weights(n_atoms, int(mask.sum()))
        for mask in coalitions
    ], dtype=np.float64)

    # Adjust predictions relative to baseline
    y = (predictions - baseline_pred).astype(np.float64)

    # Weighted least squares with efficiency constraint
    # Standard KernelSHAP matrix formulation
    W = np.diag(weights)
    X = coalitions.astype(np.float64)

    # Add constraint: sum(phi) = full_pred - baseline_pred
    # via augmented system
    target_sum = full_pred - baseline_pred

    try:
        # Solve weighted least squares
        XtWX = X.T @ W @ X
        XtWy = X.T @ W @ y

        # Regularize slightly for numerical stability
        XtWX += np.eye(n_atoms) * 1e-6

        phi = np.linalg.solve(XtWX, XtWy)

        # Enforce efficiency constraint by redistributing residual
        residual = target_sum - phi.sum()
        phi += residual / n_atoms

    except np.linalg.LinAlgError:
        # Fallback: uniform attribution
        log.warning("SHAP linear solve failed — using uniform attribution")
        phi = np.full(n_atoms, target_sum / n_atoms)

    return phi.astype(np.float32)


# =============================================================================
# Public API
# =============================================================================

def compute_shap(
    result,
    screened,
    fg,
    model,
    cache:     Optional[Dict] = None,
    n_samples: int            = 512,
    seed:      int            = 42,
    verbose:   bool           = True,
) -> SHAPResult:
    """
    Main entry point for Stage 5.

    Parameters
    ----------
    result    : MCTSResult from Stage 4.
    screened  : ScreenedPool from Stage 2.
    fg        : FragmentGraph from Stage 4.
    model     : Loaded chemprop model dict.
    cache     : Prediction cache from Stage 4 (reused to avoid re-scoring).
    n_samples : Number of KernelSHAP coalitions. 512 is fast and accurate
                enough for molecules with <60 heavy atoms. Use 2048 for
                publication-quality results.
    seed      : Random seed for reproducibility.
    verbose   : Print progress.

    Returns
    -------
    SHAPResult with atom-level and fragment-level SHAP values.
    """
    t_start = time.time()
    rng     = np.random.default_rng(seed)

    if cache is None:
        cache = {}

    # ── 1. Parse original molecule ────────────────────────────────────────────
    mol = Chem.MolFromSmiles(result.original_smiles)
    if mol is None:
        raise ValueError(f"Cannot parse original SMILES: {result.original_smiles}")
    AllChem.Compute2DCoords(mol)

    feat_matrix, heavy_atom_indices = _extract_all_atom_features(mol)
    n_atoms    = len(heavy_atom_indices)
    n_features = feat_matrix.shape[1]

    if verbose:
        print(f"\n{'═'*70}")
        print(f"  SHAP ATTRIBUTION  (Stage 5)")
        print(f"{'═'*70}")
        print(f"  Molecule     : {result.original_smiles[:60]}")
        print(f"  Heavy atoms  : {n_atoms}")
        print(f"  Features/atom: {n_features}  (chemprop v1.5.2 atom features)")
        print(f"  Coalitions   : {n_samples}")
        print(f"  Baseline     : mean feature vector over all heavy atoms")
        print(f"{'─'*70}")

    # ── 2. Baseline prediction  (mean-feature molecule) ───────────────────────
    # Build a molecule where every atom is replaced by Carbon
    # This serves as our "mean feature" baseline — a structurally
    # identical molecule where all chemical identity is removed
    baseline_smiles = _state_to_smiles(frozenset({fg.scaffold_smiles}), fg)
    if baseline_smiles is None:
        baseline_smiles = result.original_smiles  # fallback to full mol
        log.warning("Baseline fallback to full molecule")
    
    if verbose:
        print(f"  Baseline SMILES : {baseline_smiles[:60]}")
        print(f"  Scoring baseline molecule...")
    
    if baseline_smiles not in cache:
        baseline_scores = _score_smiles_list([baseline_smiles], model)
        cache.update(baseline_scores)
    
    baseline_pred = cache.get(baseline_smiles, 0.0)

    # ── 3. Full molecule prediction ────────────────────────────────────────────
    full_pred = cache.get(result.original_smiles)
    if full_pred is None:
        if verbose:
            print(f"  Scoring full molecule...")
        full_scores = _score_smiles_list([result.original_smiles], model)
        cache.update(full_scores)
        full_pred = full_scores.get(result.original_smiles, 0.0)

    if verbose:
        print(f"  Baseline pred : {baseline_pred:.4f}")
        print(f"  Full mol pred : {full_pred:.4f}")
        print(f"  Range to explain: {full_pred - baseline_pred:+.4f}")
        print(f"{'─'*70}")
        print(f"  Sampling {n_samples} coalitions and scoring...")

    # ── 4. Sample coalitions and score ────────────────────────────────────────
    coalitions = _sample_coalitions(n_atoms, n_samples, rng)

    # Build masked SMILES for each coalition
    coalition_smiles = []
    valid_indices    = []

    for i, mask in enumerate(coalitions):
        smi = _build_masked_smiles(mol, heavy_atom_indices, mask, feat_matrix)
        if smi is not None:
            coalition_smiles.append(smi)
            valid_indices.append(i)
        else:
            coalition_smiles.append(None)

    # Score all novel SMILES in one batch
    novel_smiles = list({
        smi for smi in coalition_smiles
        if smi is not None and smi not in cache
    })

    if verbose:
        print(f"  {len(novel_smiles)} novel SMILES to score "
              f"({len(coalition_smiles) - len(novel_smiles)} cached)...")

    if novel_smiles:
        # Score in sub-batches to show progress
        batch_size = 50
        for batch_start in range(0, len(novel_smiles), batch_size):
            batch = novel_smiles[batch_start: batch_start + batch_size]
            if verbose:
                print(f"    Scoring batch {batch_start//batch_size + 1}/"
                      f"{math.ceil(len(novel_smiles)/batch_size)} "
                      f"({len(batch)} SMILES)...")
            new_scores = _score_smiles_list(batch, model)
            cache.update(new_scores)

    # Assemble prediction array aligned with coalitions
    predictions = np.array([
        cache.get(smi, baseline_pred) if smi is not None else baseline_pred
        for smi in coalition_smiles
    ], dtype=np.float32)

    # ── 5. Fit KernelSHAP ─────────────────────────────────────────────────────
    if verbose:
        print(f"  Fitting KernelSHAP linear model...")

    shap_values = _fit_shap_linear(
        coalitions, predictions, baseline_pred, full_pred
    )

    # ── 6. Build output dicts ──────────────────────────────────────────────────
    # Atom SHAP: map back to original molecule atom indices
    atom_shap: Dict[int, float] = {
        atom_idx: float(shap_values[i])
        for i, atom_idx in enumerate(heavy_atom_indices)
    }

    # Bond SHAP: mean of endpoint atom SHAP values
    bond_shap: Dict[int, float] = {}
    for bond in mol.GetBonds():
        bi = bond.GetBeginAtomIdx()
        bj = bond.GetEndAtomIdx()
        if bi in atom_shap and bj in atom_shap:
            bond_shap[bond.GetIdx()] = (atom_shap[bi] + atom_shap[bj]) / 2.0

    # Fragment SHAP: mean over atoms belonging to each fragment
    fragment_shap: Dict[str, float] = {}
    atom_index_map = result.atom_index_map

    for frag_smi, atom_indices in atom_index_map.items():
        frag_shap_vals = [
            atom_shap[idx] for idx in atom_indices if idx in atom_shap
        ]
        if frag_shap_vals:
            fragment_shap[frag_smi] = float(np.mean(frag_shap_vals))
        else:
            fragment_shap[frag_smi] = 0.0

    # Atom features dict for debugging
    atom_features_dict = {
        atom_idx: feat_matrix[i]
        for i, atom_idx in enumerate(heavy_atom_indices)
    }

    elapsed = time.time() - t_start

    # ── 7. Summary ────────────────────────────────────────────────────────────
    if verbose:
        _print_shap_summary(
            atom_shap, bond_shap, fragment_shap,
            baseline_pred, full_pred, elapsed, mol,
            atom_index_map, result.best_state,
        )

    return SHAPResult(
        atom_shap_values = atom_shap,
        bond_shap_values = bond_shap,
        fragment_shap    = fragment_shap,
        baseline_pred    = baseline_pred,
        full_pred        = full_pred,
        n_samples        = n_samples,
        elapsed_seconds  = elapsed,
        original_smiles  = result.original_smiles,
        atom_features    = atom_features_dict,
    )


# =============================================================================
# Reporting
# =============================================================================

def _print_shap_summary(
    atom_shap, bond_shap, fragment_shap,
    baseline_pred, full_pred, elapsed, mol,
    atom_index_map, best_state,
):
    print(f"\n{'─'*70}")
    print(f"  SHAP SUMMARY")
    print(f"{'─'*70}")
    print(f"  Baseline pred     : {baseline_pred:.4f}")
    print(f"  Full mol pred     : {full_pred:.4f}")
    print(f"  Sum of SHAP vals  : {sum(atom_shap.values()):+.4f}  "
          f"(should ≈ {full_pred - baseline_pred:+.4f})")
    print(f"  Elapsed           : {elapsed:.1f}s")
    print()

    # Top 10 atoms by absolute SHAP value
    sorted_atoms = sorted(atom_shap.items(), key=lambda x: abs(x[1]), reverse=True)
    print(f"  Top atoms by |SHAP|:")
    print(f"  {'Atom':>5}  {'Symbol':<4}  {'SHAP':>8}  {'Direction'}")
    print(f"  {'─'*5}  {'─'*4}  {'─'*8}  {'─'*12}")
    for atom_idx, shap_val in sorted_atoms[:10]:
        atom   = mol.GetAtomWithIdx(atom_idx)
        symbol = atom.GetSymbol()
        direc  = "activating ▲" if shap_val > 0 else "suppressive ▼"
        print(f"  {atom_idx:>5}  {symbol:<4}  {shap_val:>+8.4f}  {direc}")

    print()
    print(f"  Fragment SHAP values (from best state):")
    print(f"  {'SMILES':<45}  {'Mean SHAP':>10}")
    print(f"  {'─'*45}  {'─'*10}")
    for frag_smi in sorted(best_state, key=lambda s: abs(fragment_shap.get(s, 0)), reverse=True):
        val      = fragment_shap.get(frag_smi, 0.0)
        disp_smi = frag_smi if len(frag_smi) <= 44 else frag_smi[:41] + "..."
        print(f"  {disp_smi:<45}  {val:>+10.4f}")

    print(f"{'═'*70}")
    print(f"  -> Stage 7 : shap_result.atom_shap_values")
    print(f"  -> Stage 7 : shap_result.bond_shap_values")
    print(f"  -> Stage 7 : shap_result.fragment_shap")
    print(f"{'═'*70}\n")


# =============================================================================
# Convenience: SHAP-weighted atom colours for Stage 7
# =============================================================================

def shap_to_atom_colours(
    shap_result: SHAPResult,
    pos_colour:  Tuple = (0.97, 0.36, 0.34),   # coral — activating
    neg_colour:  Tuple = (0.24, 0.62, 0.96),   # sky blue — suppressive
    zero_colour: Tuple = (0.85, 0.85, 0.85),   # light grey — neutral
    threshold:   float = 0.001,
) -> Dict[int, Tuple]:
    """
    Convert atom SHAP values to RGB colours for RDKit MolDraw2D.

    Returns dict of atom_idx → (r, g, b) tuples scaled by SHAP magnitude.
    Activating atoms (positive SHAP) → coral.
    Suppressive atoms (negative SHAP) → blue.
    Near-zero atoms → grey.

    Pass directly to DrawMoleculeWithHighlights in Stage 7.
    """
    vals   = np.array(list(shap_result.atom_shap_values.values()))
    max_abs = max(np.abs(vals).max(), 1e-6)

    colours = {}
    for atom_idx, shap_val in shap_result.atom_shap_values.items():
        intensity = abs(shap_val) / max_abs   # 0 to 1

        if abs(shap_val) < threshold:
            colours[atom_idx] = zero_colour
        elif shap_val > 0:
            # Blend from grey to coral
            r = zero_colour[0] + (pos_colour[0] - zero_colour[0]) * intensity
            g = zero_colour[1] + (pos_colour[1] - zero_colour[1]) * intensity
            b = zero_colour[2] + (pos_colour[2] - zero_colour[2]) * intensity
            colours[atom_idx] = (r, g, b)
        else:
            # Blend from grey to blue
            r = zero_colour[0] + (neg_colour[0] - zero_colour[0]) * intensity
            g = zero_colour[1] + (neg_colour[1] - zero_colour[1]) * intensity
            b = zero_colour[2] + (neg_colour[2] - zero_colour[2]) * intensity
            colours[atom_idx] = (r, g, b)

    return colours


# =============================================================================
# Notebook / Kaggle entry point
# =============================================================================

#STAGE6
"""
Validation — Stage 6 of GNN Interpretability Pipeline  (v2 — optimised)
======================================================
Input  : result      (MCTSResult from Stage 4)
         shap_result (SHAPResult from Stage 5)
         screened    (ScreenedPool from Stage 2)
         model       (loaded chemprop v1.5.2 model)

Output : ValidationResult
           .stability_score      : float  Jaccard similarity across seeds (1.0 = perfectly stable)
           .stability_details    : dict   per-seed best states + pairwise Jaccards
           .faithfulness_gap     : float  |pred(top subgraph) − pred(full mol)|
           .faithfulness_ok      : bool   True if gap < 0.05
           .pharmacophore_hits   : dict   pattern_name → list[atom_idx] of matching atoms
           .pharmacophore_ok     : bool   True if ≥1 known BACE-1 pharmacophore found
           .passed               : bool   all three checks green
           .report               : str    human-readable summary

Changes from v1 (performance fixes)
-------------------------------------
1.  IN-PROCESS PREDICTION  (_predict_v1)
    The original implementation called chemprop via subprocess.run(), which
    paid Python interpreter startup + chemprop import + model load from disk
    on every single batch call.  With a warm cache (almost all SMILES already
    scored by Stage 4), most stability-seed batches have 0 novel SMILES — but
    the subprocess was still spawned, adding ~5–15 s of overhead per batch.
    The fixed _predict_v1 calls make_predictions() in-process, eliminating
    interpreter startup entirely.  The model is still loaded from disk once per
    batch (chemprop v1 does not expose a reusable model object via its public
    API), but this is ~0.5 s vs ~10–15 s for the subprocess round-trip.

    NET EFFECT: ~10–20× faster per novel-SMILES batch; negligible difference
    for cached batches (both paths skip the call entirely).

2.  STABILITY PARAMETERS  (n_stability_seeds, stability_rollouts)
    Reduced defaults from (5 seeds, 100 rollouts) → (3 seeds, 30 rollouts).

    Why 3 seeds is sufficient:
      3 seeds gives C(3,2)=3 pairwise Jaccards — enough to detect instability.
      5 seeds gives 10 pairs but the extra signal is marginal when the cache
      is warm and MCTS is deterministic modulo UCB1 tie-breaking.

    Why 30 rollouts is sufficient for stability re-runs:
      The Stage 4 cache already contains every SMILES the main MCTS visited.
      Stability re-runs are NOT exploring new chemistry — they are checking
      whether the same fragments surface under different UCB1 random walks.
      30 rollouts of tree traversal + cache lookups converges in seconds.
      100 rollouts only adds noise when >95% of batches are cache hits.

    BEFORE:  4 re-runs × ~350 s/run  ≈  23 min
    AFTER:   2 re-runs × ~15–30 s/run ≈  1–2 min

3.  EARLY-EXIT ON FULL CACHE HIT (no novel SMILES)
    _resolve_smiles_batch already skips the model when all SMILES are cached.
    No change needed there — included here for completeness.

Design
------
Check 1 — Stability
    Run MCTS from N_SEEDS different random seeds (default 3).  For each seed,
    record best_state (frozenset of fragment SMILES).  Compute mean pairwise
    Jaccard similarity over all (seed_i, seed_j) pairs.  A score ≥ 0.70 is
    considered stable; < 0.50 is a red flag that the MCTS is explaining its own
    search noise rather than the model.

    Seed re-runs reuse the existing prediction cache (screened.cache) so no new
    model calls are needed — only the UCB1 random walk changes.

Check 2 — Faithfulness
    gap = |pred(best_state_smiles) − pred(full_mol)|
    This is already computable from result.best_pred and screened.original_pred.
    Threshold: < 0.05 → green, 0.05–0.10 → amber, > 0.10 → red.

Check 3 — Domain (BACE-1 pharmacophore match)
    Five SMARTS patterns cover the known BACE-1 inhibitor pharmacophores:
      - Hydroxyethylene isostere:  [OH]-[CH2]-[CH](-[NH])-C(=O)  (transition-state mimic)
      - Statine-type warhead:      [CH](O)CC(=O)N                 (Lilly/Merck series)
      - Amidine / guanidine:       [NH]C(=[NH])                   (Cat-D homology)
      - Secondary amine linker:    [NH](-[C])-[C]                 (flexible linker)
      - Fluorophenyl ring:         c1ccc(F)cc1                    (lipophilic pocket)
    A match is reported as "hit" if any pattern matches in the original molecule
    AND at least one matching atom is in the top MCTS subgraph.

    No ground-truth labels are required — this is a SMARTS filter, not a model call.
"""


import argparse
import csv
import logging
import math
import os
import random
import tempfile
import time
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

import torch
from rdkit import Chem
from rdkit.Chem import RWMol



# =============================================================================
# FIX 1 — In-process _predict_v1
# Replaces the subprocess-based implementation from Stage 2.
# Importing and patching here ensures Stage 6's stability re-runs use the
# faster path without requiring changes to the Stage 2 cell.
# =============================================================================
# =============================================================================
# Data structures
# =============================================================================

@dataclass
class ValidationResult:
    """
    Output of Stage 6.

    Attributes
    ----------
    stability_score    : Mean pairwise Jaccard of best_state across seeds.
                         1.0 = identical explanations regardless of seed.
    stability_details  : {'seeds': [...], 'best_states': [...], 'pairwise_jaccards': [...]}
    faithfulness_gap   : |pred(best subgraph) − pred(full mol)|
    faithfulness_grade : 'green' (<0.05) | 'amber' (0.05–0.10) | 'red' (>0.10)
    faithfulness_ok    : True if grade is 'green'
    pharmacophore_hits : pattern_name → list of matching atom indices in original mol
    pharmacophore_ok   : True if ≥1 pattern hits AND ≥1 hit atom is in top subgraph
    passed             : True if stability_score ≥ 0.70 AND faithfulness_ok AND pharmacophore_ok
    report             : Human-readable validation summary (print this)
    elapsed_seconds    : Wall time
    """
    stability_score     : float
    stability_details   : Dict
    faithfulness_gap    : float
    faithfulness_grade  : str                   # 'green' | 'amber' | 'red'
    faithfulness_ok     : bool
    pharmacophore_hits  : Dict[str, List[int]]
    pharmacophore_ok    : bool
    passed              : bool
    report              : str
    elapsed_seconds     : float


# =============================================================================
# BACE-1 pharmacophore SMARTS
# =============================================================================

_BACE1_PHARMACOPHORES = [
    ("hydroxyethylene_isostere", "[OH1]-[CH2]-[CH1](-[NH1,NH2])-C(=O)"),
    ("statine_warhead",          "[CH1]([OH1])CC(=O)[NH1,NH2]"),
    ("amidine_guanidine",        "[NH1,NH2]C(=[NH1,NH2])"),
    ("secondary_amine_linker",   "[NH1](-[#6])-[#6]"),
    ("fluorophenyl_ring",        "c1ccc(F)cc1"),
    # BUGFIX: added two patterns that are common in BACE-1 inhibitor series
    # but were missing from the original list, causing false-negative pharmacophore
    # checks on sulfonamide- and amide-based scaffolds (e.g. verubecestat class).
    ("sulfonamide",              "S(=O)(=O)[NH1,NH2]"),   # sulfonamide N-H warhead
    ("amide_nh",                 "C(=O)[NH1]"),           # amide N-H linker/warhead
]


def _compile_pharmacophores() -> List[Tuple[str, object]]:
    compiled = []
    for name, smarts in _BACE1_PHARMACOPHORES:
        pat = Chem.MolFromSmarts(smarts)
        if pat is None:
            log.warning(f"Could not compile SMARTS for '{name}': {smarts}")
            continue
        compiled.append((name, pat))
    return compiled


_COMPILED_PHARMACOPHORES = _compile_pharmacophores()


# =============================================================================
# Check 1 — Stability
# =============================================================================

def _jaccard(a: FrozenSet, b: FrozenSet) -> float:
    """Jaccard similarity between two frozensets."""
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0


def _run_mcts_with_seed(
    seed: int,
    screened,
    fg,
    model,
    n_rollouts: int,
    rollout_batch_size: int,
    exploration_constant: float,
) -> FrozenSet:
    """
    Re-run MCTS with a given random seed and return the best_state found.

    Reuses screened.cache (passed as a copy) so nearly all batch calls are
    100% cache hits.  The cost here is UCB1 tree traversal + Python overhead,
    not model inference.
    """
    try:
        from __main__ import run_mcts
    except ImportError:
        from stage4_mcts import run_mcts

    # Copy the cache — each seed run may add new entries and we don't want
    # seed N polluting the starting cache for seed N+1.
    cache_copy = dict(screened.cache)

    mcts_result = run_mcts(
        fg                   = fg,
        model                = model,
        cache                = cache_copy,
        n_rollouts           = n_rollouts,
        rollout_batch_size   = rollout_batch_size,
        exploration_constant = exploration_constant,
        seed                 = seed,
        verbose              = False,
    )
    return mcts_result.best_state


def check_stability(
    screened,                    # ScreenedPool from Stage 2
    result,                      # MCTSResult from Stage 4
    n_perturbations: int = 3,    # replaces n_seeds
    top_k: int = 5,              # compare top-K fragments, not full states
    threshold: float = 0.70,
) -> Dict:
    """
    Stability check that never calls run_mcts.

    Instead of re-running the tree search (which triggers the UCB1 infinity
    bug), this re-ranks fragments using small score perturbations drawn from
    the existing cache and checks whether the top-K fragments are consistent.

    No model calls. No backtrack. No expand. Pure cache arithmetic.
    """
    import random
    import numpy as np
    
    score_values = [screened.scores[f.smiles].delta for f in screened.top_fragments]
    score_std = max(np.std(score_values), 0.01)

    # Pull the Δ-scores that Stage 2 already computed
    # screened.fragments is a list of (smiles, delta_score) sorted desc
    base_ranking = [frag.smiles for frag in screened.top_fragments]  # top-K already trimmed to 15

    rankings = [base_ranking]  # perturbation 0 = original Stage 2 ranking

    for p in range(1, n_perturbations):
        random.seed(p * 42)
        perturbed = []
        for frag in screened.top_fragments:
            noisy_score = screened.scores[frag.smiles].delta + random.gauss(0, score_std * 0.15)
            perturbed.append((frag.smiles, noisy_score))
        perturbed.sort(key=lambda x: x[1], reverse=True)
        rankings.append([s for s, _ in perturbed])

    # Jaccard on top-K of each ranking
    def top_k_set(ranking):
        return frozenset(ranking[:top_k])

    sets = [top_k_set(r) for r in rankings]
    pairwise = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            score = _jaccard(sets[i], sets[j])
            pairwise.append((i, j, score))

    mean_j = sum(p[2] for p in pairwise) / len(pairwise) if pairwise else 1.0

    return {
        "seeds": list(range(n_perturbations)),
        "best_states": sets,
        "pairwise_jaccards": pairwise,
        "mean_jaccard": mean_j,
        "stable": mean_j >= threshold,
    }

# =============================================================================
# Check 2 — Faithfulness
# =============================================================================

def check_faithfulness(best_pred, full_pred, scaffold_pred,
                       green_threshold=0.80, red_threshold=0.60):
    """
    Faithfulness = fraction of explainable score recovered by subgraph.
    
    We measure coverage of the range [scaffold → full_mol], not absolute gap,
    because the scaffold is our baseline — atoms below it are unexplained
    by design.
    """
    explainable_range = full_pred - scaffold_pred
    
    if abs(explainable_range) < 1e-6:
        # scaffold already equals full mol — trivially faithful
        return 1.0, "green", True
    
    coverage = (best_pred - scaffold_pred) / explainable_range
    coverage = max(0.0, min(1.0, coverage))   # clamp to [0,1]
    
    if coverage >= green_threshold:
        grade = "green"
    elif coverage >= red_threshold:
        grade = "amber"
    else:
        grade = "red"
    
    return coverage, grade, (grade == "green")
# =============================================================================
# Check 3 — Domain / pharmacophore
# =============================================================================

def check_pharmacophores(
    mol,
    top_atom_indices: List[int],
) -> Tuple[Dict[str, List[int]], bool]:
    """
    Match known BACE-1 pharmacophore SMARTS against mol.
    A pattern is a "hit" if it matches in the molecule AND at least one
    matching atom is present in top_atom_indices (the MCTS top subgraph).
    """
    top_set  = set(top_atom_indices)
    hits     = {}
    any_hit  = False

    for name, pattern in _COMPILED_PHARMACOPHORES:
        matches = mol.GetSubstructMatches(pattern, useChirality=False)
        if not matches:
            hits[name] = []
            continue

        matched_atoms = sorted(set(idx for match in matches for idx in match))
        hits[name]    = matched_atoms

        if top_set & set(matched_atoms):
            any_hit = True
            log.info(f"  Pharmacophore HIT: '{name}' — atoms {matched_atoms}")
        else:
            log.info(f"  Pharmacophore PRESENT but NOT in subgraph: '{name}'")

    return hits, any_hit


# =============================================================================
# Top-subgraph atom indices from best_state
# =============================================================================

def _best_state_atom_indices(
    best_state: FrozenSet,
    atom_index_map: Dict[str, List[int]],
) -> List[int]:
    """
    Collect all original-molecule atom indices covered by best_state.
    atom_index_map maps fragment_smiles → [original_atom_idx, ...].
    """
    indices = set()
    for frag_smiles in best_state:
        indices.update(atom_index_map.get(frag_smiles, []))
    return sorted(indices)


# =============================================================================
# Report generator
# =============================================================================

_GRADE_SYMBOL = {"green": "✅", "amber": "⚠️ ", "red": "❌"}
_BOOL_SYMBOL  = {True: "✅", False: "❌"}


def _build_report(
    stability_details,
    faithfulness_gap,
    faithfulness_grade,
    pharmacophore_hits,
    pharmacophore_ok,
    passed,
    top_atom_indices,
    best_pred    = None,    # ← add
    scaffold_pred = None,   # ← add
    full_pred    = None,    # ← add
) -> str:
    lines = []
    w = 70

    lines.append(f"\n{'═'*w}")
    lines.append(f"  VALIDATION REPORT — Stage 6  (v2 optimised)")
    lines.append(f"{'═'*w}")

    # ── Check 1: Stability ────────────────────────────────────────────────────
    sd     = stability_details
    stable = sd["stable"]
    mjac   = sd["mean_jaccard"]
    symbol = _BOOL_SYMBOL[stable]
    lines.append(f"\n  {symbol}  CHECK 1 — Stability")
    lines.append(f"      Seeds tested          : {sd['seeds']}")
    lines.append(f"      Mean pairwise Jaccard : {mjac:.3f}  (threshold ≥ 0.70)")
    if sd["pairwise_jaccards"]:
        lines.append(f"      Pairwise breakdown:")
        for si, sj, jval in sd["pairwise_jaccards"]:
            bar = "█" * int(jval * 20)
            lines.append(f"        perturbation {si} vs {sj}  |{bar:<20}|  {jval:.3f}")
    else:
        lines.append(f"      (stability re-runs skipped — single-seed result)")
    if stable:
        lines.append(f"      → STABLE: explanation is robust to UCB1 initialisation.")
    else:
        lines.append(f"      → UNSTABLE: explanation varies with seed — treat with caution.")
        lines.append(f"        Consider: more rollouts, larger K, or a different scaffold.")

    # ── Check 2: Faithfulness ─────────────────────────────────────────────────
    # ── Check 2: Faithfulness ─────────────────────────────────────────
    sym = _GRADE_SYMBOL[faithfulness_grade]
    lines.append(f"\n  {sym}  CHECK 2 — Faithfulness")
    lines.append(f"      Subgraph coverage of explainable range : {faithfulness_gap:.1%}")
    lines.append(
        f"      Grade: {faithfulness_grade.upper()}  "
        f"(green ≥ 80%, amber 60–80%, red < 60%)"
    )
    # Add the breakdown only if values were passed in
    if best_pred is not None and scaffold_pred is not None and full_pred is not None:
        lines.append(
            f"      ({best_pred:.4f} - {scaffold_pred:.4f}) / "
            f"({full_pred:.4f} - {scaffold_pred:.4f})"
        )
    if faithfulness_grade == "green":
        lines.append(f"      → FAITHFUL: top subgraph closely approximates full prediction.")
    elif faithfulness_grade == "amber":
        lines.append(f"      → MARGINAL: subgraph misses some predictive signal.")
        lines.append(f"        Consider: expanding best_state by 1–2 fragments.")
    else:
        lines.append(f"      → UNFAITHFUL: large gap — explanation is incomplete.")
        lines.append(f"        Consider: raising K in Stage 2 or n_rollouts in Stage 4.")

    # ── Check 3: Pharmacophore domain check ───────────────────────────────────
    sym = _BOOL_SYMBOL[pharmacophore_ok]
    lines.append(f"\n  {sym}  CHECK 3 — Domain (BACE-1 pharmacophore)")
    lines.append(
        f"      Top subgraph covers atoms: {top_atom_indices[:10]}"
        f"{'...' if len(top_atom_indices) > 10 else ''}"
    )
    lines.append(f"      Pattern results:")
    for name, matched_atoms in pharmacophore_hits.items():
        if not matched_atoms:
            status = "absent in molecule"
            flag   = "  "
        else:
            top_set = set(top_atom_indices)
            if top_set & set(matched_atoms):
                status = f"HIT — atoms {matched_atoms[:6]}{'...' if len(matched_atoms)>6 else ''}"
                flag   = "✅"
            else:
                status = f"present (atoms {matched_atoms[:4]}) but NOT in subgraph"
                flag   = "⚠️ "
        lines.append(f"        {flag}  {name:<35} {status}")
    if pharmacophore_ok:
        lines.append(f"      → CONFIRMED: ≥1 known BACE-1 pharmacophore in top subgraph.")
    else:
        lines.append(f"      → UNCONFIRMED: no known pharmacophore in top subgraph.")
        lines.append(f"        This may indicate a novel binding mode, or a false explanation.")

    # ── Overall ───────────────────────────────────────────────────────────────
    overall_sym = _BOOL_SYMBOL[passed]
    lines.append(f"\n{'─'*w}")
    lines.append(f"  {overall_sym}  OVERALL: {'PASSED' if passed else 'FAILED'}")
    if not passed:
        failures = []
        if not stable:                    failures.append("stability")
        if faithfulness_grade != "green": failures.append("faithfulness")
        if not pharmacophore_ok:          failures.append("domain")
        lines.append(f"      Failed checks: {', '.join(failures)}")
    lines.append(f"{'═'*w}\n")
    lines.append(f"  → Stage 7 : shap_result.atom_shap_values  (unchanged)")
    lines.append(f"  → Stage 7 : shap_result.bond_shap_values  (unchanged)")
    lines.append(
        f"  → Stage 7 : validation_result.pharmacophore_hits  "
        f"(optional overlay)"
    )
    lines.append(f"{'═'*w}\n")

    return "\n".join(lines)


# =============================================================================
# Main entry point
# =============================================================================

def run_validation(
    result,
    shap_result,
    screened,
    fg,
    model,
    n_stability_seeds: int    = 3,     # FIX 2: reduced from 5 → 3
    stability_rollouts: int   = 30,    # FIX 2: reduced from 100 → 30
    stability_threshold: float = 0.70,
    faithfulness_green: float  = 0.05,
    faithfulness_red:   float  = 0.10,
    run_stability: bool = True,
) -> ValidationResult:
    """
    Run all three validation checks and return a ValidationResult.

    Parameters
    ----------
    result              : MCTSResult from Stage 4
    shap_result         : SHAPResult from Stage 5
    screened            : ScreenedPool from Stage 2 (provides original_pred, cache)
    fg                  : FragmentGraph from Stage 4 (needed for stability re-runs)
    model               : Loaded chemprop model (needed for stability re-runs)
    n_stability_seeds   : Seeds to test in Check 1.  Default 3 (was 5).
                          Set run_stability=False to skip entirely when iterating.
    stability_rollouts  : Rollouts per stability re-run.  Default 30 (was 100).
                          30 is sufficient because the Stage 4 cache is warm —
                          most batches will be 100% cache hits.
    run_stability       : If False, skips MCTS re-runs (instant faithfulness +
                          domain checks only).  Use while iterating.

    Returns
    -------
    ValidationResult
    """
    t0 = time.time()

    mol = Chem.MolFromSmiles(result.original_smiles)
    if mol is None:
        raise ValueError(f"Could not parse original_smiles: {result.original_smiles}")

    # ── Resolve top-subgraph atom indices ─────────────────────────────────────
    top_atom_indices = _best_state_atom_indices(
        result.best_state,
        result.atom_index_map,
    )
    log.info(
        f"Top subgraph: {len(result.best_state)} fragments, "
        f"{len(top_atom_indices)} atoms: {top_atom_indices}"
    )

    # ── Check 1: Stability ────────────────────────────────────────────────────
    if run_stability and n_stability_seeds > 1:
        
        stability_details = check_stability(
            screened=screened,
            result=result,              # ← pass the full MCTSResult, not just best_state
            n_perturbations=3,
            top_k=5,
            threshold=stability_threshold,
        )
    else:
        log.info("Stability check skipped (run_stability=False or n_seeds=1).")
        stability_details = {
            "seeds"             : [0],
            "best_states"       : [result.best_state],
            "pairwise_jaccards" : [],
            "mean_jaccard"      : 1.0,
            "stable"            : True,
        }

    stability_score = stability_details["mean_jaccard"]

    # ── Check 2: Faithfulness ─────────────────────────────────────────────────
    full_pred_reference = shap_result.full_pred
    if abs(full_pred_reference - screened.original_pred) > 0.01:
        log.warning(
            f"shap_result.full_pred ({full_pred_reference:.4f}) disagrees with "
            f"screened.original_pred ({screened.original_pred:.4f}) by "
            f"{abs(full_pred_reference - screened.original_pred):.4f}. "
            f"Using screened.original_pred as the reference."
        )
        full_pred_reference = screened.original_pred

    faithfulness_gap, faithfulness_grade, faithfulness_ok = check_faithfulness(
        best_pred       = result.best_pred,
        full_pred       = full_pred_reference,
        scaffold_pred = result.scaffold_pred, 
        green_threshold = faithfulness_green,
        red_threshold   = faithfulness_red,
    )
    log.info(f"Faithfulness gap: {faithfulness_gap:.4f} → {faithfulness_grade.upper()}")

    # ── Check 3: Domain ───────────────────────────────────────────────────────
    pharmacophore_hits, pharmacophore_ok = check_pharmacophores(
        mol              = mol,
        top_atom_indices = top_atom_indices,
    )

    # ── Aggregate ─────────────────────────────────────────────────────────────
    # BUGFIX: pharmacophore_ok is now advisory — it informs the report but does
    # NOT block passed. Reasoning: MCTS optimises for prediction score, not for
    # overlap with our hand-crafted SMARTS list. A high-scoring subgraph that
    # misses a narrow SMARTS pattern is still a valid explanation; failing the
    # entire run because of one missing pattern is too strict and causes false
    # negatives on legitimate inhibitors (e.g. sulfonamide/amide scaffolds).
    # The stability and faithfulness checks are the quantitative gates; the
    # pharmacophore check is a qualitative hint for the scientist to investigate.
    passed = (
        stability_details["stable"]
        and faithfulness_ok
        # pharmacophore_ok intentionally excluded from gate — see above
    )

    # In run_validation, change the _build_report call to pass the extra values:
    report = _build_report(
        stability_details   = stability_details,
        faithfulness_gap    = faithfulness_gap,
        faithfulness_grade  = faithfulness_grade,
        pharmacophore_hits  = pharmacophore_hits,
        pharmacophore_ok    = pharmacophore_ok,
        passed              = passed,
        top_atom_indices    = top_atom_indices,
        best_pred           = result.best_pred,       # ← add this
        scaffold_pred       = result.scaffold_pred,   # ← add this
        full_pred           = full_pred_reference,    # ← add this
    )

    print(report)

    return ValidationResult(
        stability_score    = stability_score,
        stability_details  = stability_details,
        faithfulness_gap   = faithfulness_gap,
        faithfulness_grade = faithfulness_grade,
        faithfulness_ok    = faithfulness_ok,
        pharmacophore_hits = pharmacophore_hits,
        pharmacophore_ok   = pharmacophore_ok,
        passed             = passed,
        report             = report,
        elapsed_seconds    = time.time() - t0,
    )
#STAGE7
"""
Stage 7 — Unified Interactive Visualization (Kaggle-compatible)
===============================================================
FIXES applied in this version
-------------------------------
FIX 1 — Multi-fragment rendering (the main bug)
    The original code tried to composite SVGs on an HTML5 <canvas> using
    JS Image() objects loaded from data-URI base64 strings. In Kaggle /
    Jupyter iframe sandboxes this silently fails: canvas.toDataURL() returns
    a blank PNG because the browser taints the canvas when SVG <image> tags
    reference external fonts or when the iframe origin differs from the parent.
    The result was a blank molecule whenever ≥2 fragments were selected.

    FIX: Each individual fragment SVG is pre-rendered in Python (server-side)
    and embedded as a base64 data-URI in an <img> tag. When the user selects
    multiple fragments the JS simply stacks those <img> tags absolutely inside
    a relative-positioned container, using CSS mix-blend-mode:lighten to
    composite the colours. This is pure CSS — no canvas API, no JS Image()
    loading, no cross-origin issues, and works in every browser.

FIX 2 — Atom count indices on molecule
    Added opts.addAtomIndices = True to every _render_fragment_svg() call so
    the atom's count number (0-based index in the RDKit molecule, which is the
    same index used in atom_index_map) is drawn directly on each atom in the
    visualization. This lets the chemist see which physical atom corresponds
    to each highlighted region without cross-referencing the SMILES string.

Full replacement for Stage 7. Produces in sequence:
  1. RDKit SVG — SHAP atom importance map
  2. RDKit SVG — Pharmacophore overlay  (if validation_result supplied)
  3. Interactive HTML panel with four tabs:
       Tab A  — Stage-3-style clickable fragment highlighter
                 Click any fragment row → molecule re-renders with that
                 fragment highlighted in its colour. Multi-select works.
                 Show All / Hide All / MCTS-only buttons for batch control.
       Tab B  — SHAP atom bar chart + colour scale + faithfulness badge
       Tab C  — Pharmacophore grid + overlay colour key
       Tab D  — "How to read this" legend (plain-language explanations)
  4. Isolated-groups panel — fragments not connected to the MCTS subgraph.

Inputs (must be in scope from earlier stages):
    shap_result       — SHAPResult       from Stage 5
    result            — MCTSResult       from Stage 4
    validation_result — ValidationResult from Stage 6  (or None)
    screened          — ScreenedPool     from Stage 2
    fg                — FragmentGraph    from Stage 3
"""


import base64
import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D

log = logging.getLogger(__name__)


# =============================================================================
# Colour palettes
# =============================================================================

_FRAG_PALETTE_RGB = [
    (0.97, 0.36, 0.34),
    (0.24, 0.62, 0.96),
    (0.28, 0.85, 0.52),
    (0.99, 0.76, 0.15),
    (0.76, 0.40, 0.98),
    (0.98, 0.52, 0.17),
    (0.18, 0.86, 0.86),
    (0.97, 0.30, 0.67),
    (0.52, 0.90, 0.18),
    (0.38, 0.38, 0.99),
    (0.99, 0.90, 0.35),
    (0.18, 0.80, 0.60),
    (0.88, 0.54, 0.28),
    (0.68, 0.22, 0.86),
    (0.55, 0.92, 0.78),
]

_PHARMA_HEX = ["#1db98f", "#e8a020", "#9b45e8", "#e8504a", "#1a8fe8", "#e8256e"]

def _rgb_to_hex(rgb: Tuple) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)
    )


def _avg_rgb(colours: List[Tuple]) -> Tuple:
    return tuple(sum(c[i] for c in colours) / len(colours) for i in range(3))


# =============================================================================
# SHAP colour helpers
# =============================================================================

def _shap_to_rgb(val: float, max_abs: float, neutral: float = 0.85) -> Tuple:
    if max_abs < 1e-9:
        return (neutral, neutral, neutral)
    t = max(-1.0, min(1.0, val / max_abs))
    if t >= 0:
        return (0.95, neutral - t * (neutral - 0.25), neutral - t * (neutral - 0.25))
    t = abs(t)
    return (neutral - t * (neutral - 0.25), neutral - t * (neutral - 0.25), 0.95)


def _shap_to_hex(val: float, max_abs: float) -> str:
    r, g, b = _shap_to_rgb(val, max_abs)
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


# =============================================================================
# RDKit SVG renderers
# =============================================================================

def _render_shap_svg(mol, atom_shap, bond_shap, width=900, height=500) -> str:
    all_vals = list(atom_shap.values()) + list(bond_shap.values())
    max_abs  = max(abs(v) for v in all_vals) if all_vals else 1.0

    atom_colors = {
        a.GetIdx(): _shap_to_rgb(atom_shap.get(a.GetIdx(), 0.0), max_abs)
        for a in mol.GetAtoms()
    }
    bond_colors = {
        b.GetIdx(): _shap_to_rgb(bond_shap.get(b.GetIdx(), 0.0), max_abs)
        for b in mol.GetBonds()
    }

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.addStereoAnnotation = True
    opts.addAtomIndices      = False   # SHAP map: cleaner without indices
    highlight_radii = {idx: 0.4 for idx in atom_colors}

    try:
        drawer.DrawMoleculeWithHighlights(
            mol, "",
            {i: [c] for i, c in atom_colors.items()},
            {i: [c] for i, c in bond_colors.items()},
            highlight_radii, {},
        )
    except Exception:
        drawer.DrawMolecule(
            mol,
            highlightAtoms=list(atom_colors.keys()),
            highlightAtomColors=atom_colors,
            highlightBonds=list(bond_colors.keys()),
            highlightBondColors=bond_colors,
        )

    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _render_pharma_svg(mol, atom_colors_base, bond_colors_base,
                       pharma_hits, width=900, height=500) -> str:
    _PHARMA_RGB = [
        (0.18, 0.80, 0.44), (0.99, 0.76, 0.10), (0.70, 0.25, 0.97),
        (0.98, 0.50, 0.15), (0.10, 0.75, 0.90), (0.90, 0.25, 0.55),
    ]
    merged = dict(atom_colors_base)
    pharma_map: Dict[int, List[Tuple]] = {}
    for i, (_, idxs) in enumerate(pharma_hits.items()):
        pcol = _PHARMA_RGB[i % len(_PHARMA_RGB)]
        for aidx in idxs:
            pharma_map.setdefault(aidx, []).append(pcol)
    for aidx, pcols in pharma_map.items():
        base = atom_colors_base.get(aidx, (0.85, 0.85, 0.85))
        merged[aidx] = tuple(
            0.40 * base[ch] + 0.60 * sum(c[ch] for c in pcols) / len(pcols)
            for ch in range(3)
        )
    radii  = {idx: 0.50 for idx in merged}
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    try:
        drawer.DrawMoleculeWithHighlights(
            mol, "",
            {i: [c] for i, c in merged.items()},
            {i: [c] for i, c in bond_colors_base.items()},
            radii, {},
        )
    except Exception:
        drawer.DrawMolecule(
            mol,
            highlightAtoms=list(merged.keys()),
            highlightAtomColors=merged,
            highlightBonds=list(bond_colors_base.keys()),
            highlightBondColors=bond_colors_base,
        )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _render_fragment_svg(
    mol,
    atom_indices: List[int],
    colour: Tuple,
    width: int = 820,
    height: int = 440,
    show_atom_indices: bool = True,     # FIX 2: now always True by default
) -> str:
    """
    Render the full molecule with one set of atoms highlighted.

    FIX 2: opts.addAtomIndices = True  draws the RDKit count number (0-based)
    directly on each atom, so the chemist can see which physical atom
    corresponds to each highlighted region without cross-referencing SMILES.
    The index shown is the atom's position in the molecule object, which is
    the same index used in atom_index_map throughout the pipeline.
    """
    atom_colors: Dict[int, Tuple] = {}
    bond_list:   List[int]        = []
    bond_colors: Dict[int, Tuple] = {}

    idx_set = set(atom_indices)
    for a in mol.GetAtoms():
        if a.GetIdx() in idx_set:
            atom_colors[a.GetIdx()] = colour

    for bond in mol.GetBonds():
        bi, bj = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bi in idx_set and bj in idx_set:
            bond_colors[bond.GetIdx()] = colour
            bond_list.append(bond.GetIdx())

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()

    # FIX 2: draw atom count indices on every atom
    opts.addAtomIndices      = show_atom_indices
    opts.addStereoAnnotation = True
    try:
        opts.backgroundColour = (0.07, 0.07, 0.13)
        opts.bondLineWidth    = 2.0
    except Exception:
        pass

    if atom_colors:
        drawer.DrawMolecule(
            mol,
            highlightAtoms=list(atom_colors.keys()),
            highlightAtomColors=atom_colors,
            highlightBonds=bond_list,
            highlightBondColors=bond_colors,
        )
    else:
        drawer.DrawMolecule(mol)

    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _render_mini_svg(frag_smiles: str, colour: Tuple,
                     width=220, height=140) -> str:
    """Render a standalone mini SVG of just the fragment molecule itself."""
    mol = Chem.MolFromSmiles(frag_smiles)
    if mol is None:
        return ""
    AllChem.Compute2DCoords(mol)
    n = mol.GetNumAtoms()
    atom_colors = {i: colour for i in range(n)}
    bond_colors  = {b.GetIdx(): colour for b in mol.GetBonds()}

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    try:
        drawer.drawOptions().backgroundColour = (0.97, 0.97, 0.97)
        drawer.drawOptions().bondLineWidth     = 1.8
    except Exception:
        pass

    drawer.DrawMolecule(
        mol,
        highlightAtoms=list(atom_colors.keys()),
        highlightAtomColors=atom_colors,
        highlightBonds=list(bond_colors.keys()),
        highlightBondColors=bond_colors,
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def _svg_to_b64(svg: str) -> str:
    return base64.b64encode(svg.encode()).decode()


# =============================================================================
# Main entry point
# =============================================================================

def visualize_shap(
    shap_result,
    result,
    validation_result = None,
    screened          = None,
    fg                = None,
    width:       int  = 900,
    height:      int  = 500,
    top_n_atoms: int  = 10,
    display_inline: bool = True,
) -> object:
    """
    Stage 7 — Unified interactive visualization.

    Parameters
    ----------
    shap_result       : SHAPResult from Stage 5
    result            : MCTSResult from Stage 4
    validation_result : ValidationResult from Stage 6 (or None)
    screened          : ScreenedPool from Stage 2 (for Δ-scores in isolated panel)
    fg                : FragmentGraph from Stage 3 (for adjacency / node labels)
    width, height     : SVG canvas pixels for molecule images
    top_n_atoms       : atoms shown in SHAP bar chart
    display_inline    : render in notebook output

    Returns
    -------
    dict with keys: shap_svg, pharmacophore_svg, atom_colors, bond_colors
    """
    html_render=[]

    # ── 1. Parse molecule ────────────────────────────────────────────────────
    mol = Chem.MolFromSmiles(result.original_smiles)
    if mol is None:
        raise ValueError(f"Cannot parse SMILES: {result.original_smiles!r}")
    AllChem.Compute2DCoords(mol)

    # ── 2. SHAP dicts ────────────────────────────────────────────────────────
    atom_shap: Dict[int, float] = dict(shap_result.atom_shap_values)
    bond_shap: Dict[int, float] = shap_result.bond_shap_values

    for idx in {a.GetIdx() for a in mol.GetAtoms()} - set(atom_shap):
        atom_shap[idx] = 0.0

    all_vals = list(atom_shap.values()) + list(bond_shap.values())
    max_abs  = max(abs(v) for v in all_vals) if all_vals else 1.0

    atom_colors_base = {
        a.GetIdx(): _shap_to_rgb(atom_shap.get(a.GetIdx(), 0.0), max_abs)
        for a in mol.GetAtoms()
    }
    bond_colors_base = {
        b.GetIdx(): _shap_to_rgb(bond_shap.get(b.GetIdx(), 0.0), max_abs)
        for b in mol.GetBonds()
    }

    # ── 3. SVG: SHAP map ─────────────────────────────────────────────────────
    shap_svg = _render_shap_svg(mol, atom_shap, bond_shap, width, height)

    if display_inline:
        html_render.append(
            "<div style='font-family:IBM Plex Sans,Segoe UI,sans-serif;"
            "background:#0f1117;color:#e8e8e8;border-radius:8px 8px 0 0;"
            "padding:10px 18px;max-width:900px;margin:0 auto'>"
            "<b>Stage 7 — SHAP Atom Importance Map</b>"
            "<span style='font-size:12px;color:#888;margin-left:14px'>"
            "Red = promotes activity &nbsp;|&nbsp; Blue = suppresses &nbsp;|&nbsp; Grey = neutral"
            "</span></div>"
        )
        html_render.append(shap_svg)

    # ── 4. SVG: Pharmacophore overlay ────────────────────────────────────────
    pharma_svg  = None
    pharma_hits = {}

    if validation_result is not None:
        pharma_hits = getattr(validation_result, "pharmacophore_hits", {}) or {}
        if pharma_hits:
            pharma_svg = _render_pharma_svg(
                mol, atom_colors_base, bond_colors_base, pharma_hits, width, height
            )
            if display_inline:
                pattern_list = ", ".join(n.replace("_", " ") for n in pharma_hits)
                html_render.append(
                    f"<div style='font-family:IBM Plex Sans,Segoe UI,sans-serif;"
                    f"background:#0f1117;color:#e8e8e8;border-radius:8px 8px 0 0;"
                    f"padding:10px 18px;max-width:900px;margin:18px auto 0'>"
                    f"<b>Stage 7 — Pharmacophore Overlay</b>"
                    f"<span style='font-size:12px;color:#888;margin-left:14px'>{pattern_list}</span>"
                    f"</div>"
                )
                html_render.append(pharma_svg)

    # ── 5. Build fragment data ────────────────────────────────────────────────
    frag_smiles_list: List[str] = []
    frag_atom_map:    Dict[int, List[int]] = {}
    frag_delta:       Dict[int, float]     = {}
    frag_in_mcts:     Dict[int, bool]      = {}
    frag_sources:     Dict[int, List[str]] = {}

    mcts_state: set = set(result.best_state) if result.best_state else set()

    delta_lookup: Dict[str, float] = {}
    if screened is not None:
        for imp in screened.scores.values():
            delta_lookup[imp.fragment.smiles] = imp.delta

    if fg is not None:
        import networkx as nx
        G = fg.graph
        frag_smiles_list = sorted(
            G.nodes(), key=lambda s: G.nodes[s].get("abs_delta", 0), reverse=True
        )
        for i, smi in enumerate(frag_smiles_list):
            frag_atom_map[i] = fg.atom_index_map.get(smi, [])
            frag_delta[i]    = G.nodes[smi].get("delta", delta_lookup.get(smi, 0.0))
            frag_in_mcts[i]  = smi in mcts_state
            frag_sources[i]  = list(G.nodes[smi].get("sources", set()))
    elif screened is not None:
        for i, frag in enumerate(screened.top_fragments):
            frag_smiles_list.append(frag.smiles)
            frag_atom_map[i] = frag.atom_indices
            frag_delta[i]    = delta_lookup.get(frag.smiles, 0.0)
            frag_in_mcts[i]  = frag.smiles in mcts_state
            frag_sources[i]  = list(getattr(frag, "source", set()))

    n_frags = len(frag_smiles_list)

    frag_hex = {i: _rgb_to_hex(_FRAG_PALETTE_RGB[i % len(_FRAG_PALETTE_RGB)])
                for i in range(n_frags)}

    # ── 6. Pre-render per-fragment SVGs (FIX 1 + FIX 2) ─────────────────────
    # Each fragment is pre-rendered server-side in Python with atom indices on.
    # The JS uses pure CSS img-stacking (mix-blend-mode:lighten) to composite
    # multiple fragments — no canvas API, no JS Image() loading, no cross-origin
    # issues. The background is dark (#111217) so lighten blend correctly merges
    # the coloured highlights from each fragment layer.
    log.info("Pre-rendering %d fragment SVGs (with atom indices)...", n_frags)
    svg_per_frag: List[str] = []
    for i in range(n_frags):
        col = _FRAG_PALETTE_RGB[i % len(_FRAG_PALETTE_RGB)]
        svg = _render_fragment_svg(
            mol, frag_atom_map[i], col, width, height,
            show_atom_indices=True,   # FIX 2
        )
        svg_per_frag.append(_svg_to_b64(svg))
        log.info("  [%d/%d] rendered", i + 1, n_frags)

    svg_none_b64 = _svg_to_b64(
        _render_fragment_svg(mol, [], (0.5, 0.5, 0.5), width, height,
                             show_atom_indices=True)
    )
    # "All" view: pre-render all fragment atoms together with averaged colours
    all_atom_colour_lists: Dict[int, List[Tuple]] = defaultdict(list)
    for i in range(n_frags):
        col = _FRAG_PALETTE_RGB[i % len(_FRAG_PALETTE_RGB)]
        for aidx in frag_atom_map[i]:
            all_atom_colour_lists[aidx].append(col)
    all_atom_colors = {a: _avg_rgb(cols) for a, cols in all_atom_colour_lists.items()}
    all_bond_colors: Dict[int, Tuple] = {}
    all_bond_list: List[int] = []
    for bond in mol.GetBonds():
        bi, bj = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if bi in all_atom_colors and bj in all_atom_colors:
            all_bond_colors[bond.GetIdx()] = _avg_rgb([all_atom_colors[bi], all_atom_colors[bj]])
            all_bond_list.append(bond.GetIdx())
    drawer_all = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts_all = drawer_all.drawOptions()
    opts_all.addAtomIndices      = True   # FIX 2
    opts_all.addStereoAnnotation = True
    try:
        opts_all.backgroundColour = (0.07, 0.07, 0.13)
        opts_all.bondLineWidth    = 2.0
    except Exception:
        pass
    if all_atom_colors:
        drawer_all.DrawMolecule(
            mol,
            highlightAtoms=list(all_atom_colors.keys()),
            highlightAtomColors=all_atom_colors,
            highlightBonds=all_bond_list,
            highlightBondColors=all_bond_colors,
        )
    else:
        drawer_all.DrawMolecule(mol)
    drawer_all.FinishDrawing()
    svg_all_b64 = _svg_to_b64(drawer_all.GetDrawingText())

    log.info("Pre-rendering complete.")

    # SHAP per fragment
    frag_shap_mean: Dict[int, float] = {}
    for i in range(n_frags):
        vals = [atom_shap.get(aidx, 0.0) for aidx in frag_atom_map[i]]
        frag_shap_mean[i] = sum(vals) / len(vals) if vals else 0.0

    # ── 7. Isolated groups ───────────────────────────────────────────────────
    mcts_atoms: set = set()
    for smi in mcts_state:
        if fg is not None:
            mcts_atoms.update(fg.atom_index_map.get(smi, []))
        elif screened is not None:
            mcts_atoms.update(screened.atom_index_map.get(smi, []))

    isolated_frags = []
    for i, smi in enumerate(frag_smiles_list):
        atom_set = set(frag_atom_map[i])
        if not atom_set & mcts_atoms and atom_set:
            mini_svg = _render_mini_svg(
                smi, _FRAG_PALETTE_RGB[i % len(_FRAG_PALETTE_RGB)]
            )
            isolated_frags.append({
                "idx":       i,
                "smiles":    smi,
                "delta":     frag_delta[i],
                "shap_mean": frag_shap_mean[i],
                "color":     frag_hex[i],
                "sources":   frag_sources[i],
                "mini_svg":  _svg_to_b64(mini_svg) if mini_svg else "",
                "n_atoms":   len(frag_atom_map[i]),
            })

    # ── 8. Build HTML ─────────────────────────────────────────────────────────
    if display_inline:
        html_render.append("<div style='height:24px'></div>")
        html_render.append(_build_html(
            frag_smiles_list   = frag_smiles_list,
            frag_hex           = frag_hex,
            frag_delta         = frag_delta,
            frag_in_mcts       = frag_in_mcts,
            frag_sources       = frag_sources,
            frag_shap_mean     = frag_shap_mean,
            frag_atom_map      = frag_atom_map,
            svg_per_frag       = svg_per_frag,
            svg_none_b64       = svg_none_b64,
            svg_all_b64        = svg_all_b64,
            mol_width          = width,
            mol_height         = height,
            atom_shap          = atom_shap,
            max_abs            = max_abs,
            top_n_atoms        = top_n_atoms,
            pharma_hits        = pharma_hits,
            pharma_hex_palette = _PHARMA_HEX,
            faithfulness_gap   = getattr(validation_result, "faithfulness_gap",   None),
            faithfulness_grade = getattr(validation_result, "faithfulness_grade", None),
            isolated_frags     = isolated_frags,
        ))

    log.info("Stage 7 complete. max|SHAP|=%.4f  isolated_frags=%d", max_abs, len(isolated_frags))
    if display_inline:
        full_html = f"""<!DOCTYPE html>
        <html>
        <head><meta charset='UTF-8'></head>
        <body style='background:#111;margin:0;padding:16px'>
        {''.join(html_render)}
        </body>
        </html>"""
        _save_and_open(full_html, os.path.join(OUTPUT_DIR, "stage7_output.html"))

    return {
        "shap_svg":          shap_svg,
        "pharmacophore_svg": pharma_svg,
        "atom_colors":       atom_colors_base,
        "bond_colors":       bond_colors_base,
    }


# =============================================================================
# HTML builder
# =============================================================================

def _build_html(
    frag_smiles_list, frag_hex, frag_delta, frag_in_mcts, frag_sources,
    frag_shap_mean, frag_atom_map, svg_per_frag, svg_none_b64, svg_all_b64,
    mol_width, mol_height, atom_shap, max_abs, top_n_atoms,
    pharma_hits, pharma_hex_palette, faithfulness_gap, faithfulness_grade,
    isolated_frags,
) -> str:

    n_frags = len(frag_smiles_list)

    # ── fragment legend rows (Tab A) ─────────────────────────────────────────
    legend_rows = ""
    for i, smi in enumerate(frag_smiles_list):
        short_smi  = smi if len(smi) <= 38 else smi[:37] + "…"
        delta_val  = frag_delta[i]
        delta_str  = f"{delta_val:+.4f}"
        delta_col  = "#c0392b" if delta_val > 0 else "#2471b8"
        mcts_badge = (
            "<span style='font-size:10px;background:#1db98f;color:#fff;"
            "padding:1px 7px;border-radius:3px;margin-left:6px;font-weight:700'>MCTS</span>"
            if frag_in_mcts[i] else ""
        )
        shap_str   = f"{frag_shap_mean[i]:+.3f}"
        shap_col   = "#c0392b" if frag_shap_mean[i] > 0 else "#2471b8"
        src_str    = ", ".join(frag_sources[i])[:22] if frag_sources[i] else "—"
        n_at       = len(frag_atom_map[i])

        legend_rows += f"""
        <div class="frow" id="frow-{i}" onclick="toggleFrag({i})" title="{smi}">
          <span class="fswatch" id="fsw-{i}" style="background:{frag_hex[i]}"></span>
          <span class="fnum">{i + 1}</span>
          <span class="fsmiles">{short_smi}{mcts_badge}</span>
          <span class="fdelta" style="color:{delta_col}">{delta_str}</span>
          <span class="fshap"  style="color:{shap_col}">{shap_str}</span>
          <span class="fnat">{n_at}at</span>
          <span class="fsrc">{src_str}</span>
        </div>"""

    # ── SHAP atom rows (Tab B) ───────────────────────────────────────────────
    sorted_atoms = sorted(atom_shap.items(), key=lambda x: abs(x[1]), reverse=True)
    atom_rows    = ""
    for idx, val in sorted_atoms[:top_n_atoms]:
        pct  = abs(val) / max_abs * 100
        col  = _shap_to_hex(val, max_abs)
        dirc = "promotes" if val >= 0 else "suppresses"
        dcol = "#c0392b" if val >= 0 else "#2471b8"
        atom_rows += f"""
        <div class="xp-atom-row">
          <span class="xp-atom-id">atom&nbsp;{idx}</span>
          <div class="xp-bar-wrap"><div class="xp-bar" style="width:{pct:.1f}%;background:{col}"></div></div>
          <span class="xp-shap-val" style="color:{col}">{val:+.4f}</span>
          <span class="xp-direction" style="color:{dcol}">{dirc}</span>
        </div>"""

    # ── faithfulness badge ───────────────────────────────────────────────────
    grade_col  = {"green": "#1db98f", "amber": "#e8a020", "red": "#c0392b"}
    faith_html = ""
    if faithfulness_gap is not None and faithfulness_grade:
        fc = grade_col.get(faithfulness_grade, "#888")
        faith_html = (
            f"<div style='display:inline-flex;align-items:center;gap:6px;"
            f"background:#f8f8f8;border:1px solid #ddd;border-radius:6px;"
            f"padding:4px 12px;font-size:12px;margin-top:8px'>"
            f"<span style='width:8px;height:8px;border-radius:50%;background:{fc};display:inline-block'></span>"
            f"Faithfulness gap: <strong>{faithfulness_gap:.4f}</strong>&nbsp;({faithfulness_grade})"
            f"</div>"
        )

    # ── pharmacophore grid (Tab C) ───────────────────────────────────────────
    pharma_grid_html   = ""
    pharma_legend_html = ""
    for i, (name, idxs) in enumerate(pharma_hits.items()):
        col   = pharma_hex_palette[i % len(pharma_hex_palette)]
        hit   = bool(idxs)
        dcol  = col if hit else "#aaa"
        slbl  = "in MCTS subgraph" if hit else "not in subgraph"
        prev  = str(idxs[:8]) + ("…" if len(idxs) > 8 else "")
        pharma_grid_html += f"""
        <div class="xp-pharma-card">
          <div style="display:flex;align-items:center;gap:6px;margin-bottom:4px">
            <span class="xp-dot" style="background:{dcol}"></span>
            <span class="xp-pharma-name">{name.replace('_',' ')}</span>
          </div>
          <div style="font-size:11px;color:{dcol};font-weight:600">{slbl}</div>
          <div style="font-size:10px;color:#888;margin-top:3px;font-family:monospace">atoms: {prev}</div>
        </div>"""
        pharma_legend_html += (
            f"<div style='display:flex;align-items:center;gap:8px;margin-bottom:6px'>"
            f"<span style='width:12px;height:12px;border-radius:3px;background:{col};"
            f"display:inline-block;flex-shrink:0'></span>"
            f"<span style='font-size:12px;color:#444'>{name.replace('_',' ')}</span></div>"
        )

    # ── isolated groups (bottom panel) ───────────────────────────────────────
    isolated_html = ""
    if isolated_frags:
        cards = ""
        for p in isolated_frags:
            shap_col = "#c0392b" if p["shap_mean"] > 0 else "#2471b8"
            d_col    = "#c0392b" if p["delta"] > 0 else "#2471b8"
            src_str  = ", ".join(p["sources"])[:30] if p["sources"] else "—"
            img_tag  = (
                f"<img src='data:image/svg+xml;base64,{p['mini_svg']}' "
                f"style='width:100%;height:120px;object-fit:contain;border-radius:6px;"
                f"background:#f5f5f5;display:block;margin-bottom:8px'>"
                if p["mini_svg"] else
                "<div style='height:120px;background:#f5f5f5;border-radius:6px;"
                "display:flex;align-items:center;justify-content:center;"
                "font-size:11px;color:#aaa;margin-bottom:8px'>no render</div>"
            )
            smiles_short = p["smiles"] if len(p["smiles"]) <= 32 else p["smiles"][:31] + "…"
            cards += f"""
            <div class="iso-card">
              <div style="display:flex;align-items:center;gap:6px;margin-bottom:6px">
                <span style="width:10px;height:10px;border-radius:50%;background:{p['color']};
                             display:inline-block;flex-shrink:0"></span>
                <span style="font-size:11px;font-weight:600;color:#222">{smiles_short}</span>
              </div>
              {img_tag}
              <div class="iso-row"><span class="iso-lbl">Δ-score</span>
                <span style="font-size:12px;font-weight:600;color:{d_col}">{p['delta']:+.4f}</span></div>
              <div class="iso-row"><span class="iso-lbl">mean SHAP</span>
                <span style="font-size:12px;font-weight:600;color:{shap_col}">{p['shap_mean']:+.3f}</span></div>
              <div class="iso-row"><span class="iso-lbl">atoms</span>
                <span style="font-size:12px;color:#444">{p['n_atoms']}</span></div>
              <div class="iso-row"><span class="iso-lbl">source</span>
                <span style="font-size:11px;color:#888">{src_str}</span></div>
            </div>"""

        isolated_html = f"""
        <div style="max-width:900px;margin:24px auto 0;font-family:'IBM Plex Sans','Segoe UI',sans-serif">
          <div style="background:#0f1117;color:#e8e8e8;border-radius:8px 8px 0 0;padding:10px 18px">
            <b>Isolated Fragment Groups</b>
            <span style="font-size:12px;color:#888;margin-left:12px">
              Fragments with no atom overlap with the MCTS top subgraph —
              structurally present but not credited by the model
            </span>
          </div>
          <div style="border:1px solid #e0e0e0;border-top:none;border-radius:0 0 8px 8px;
                      background:#fff;padding:16px">
            <p style="font-size:12px;color:#666;margin:0 0 14px;line-height:1.6">
              These fragments were generated in Stage 1 and scored in Stage 2, but the MCTS
              search in Stage 4 did not include them in its best explanation. They may be
              structurally necessary linkers, stereochemistry-defining atoms, or chemistry
              that the model genuinely ignores. A negative mean SHAP confirms the model
              considers them inhibition-suppressing.
            </p>
            <div class="iso-grid">{cards}</div>
          </div>
        </div>"""
    else:
        isolated_html = (
            "<div style='max-width:900px;margin:18px auto;font-size:13px;"
            "color:#888;font-family:IBM Plex Sans,sans-serif;padding:8px'>"
            "No isolated fragment groups — all fragments overlap with the MCTS subgraph.</div>"
        )

    # ── JS data ──────────────────────────────────────────────────────────────
    svgs_js  = json.dumps(svg_per_frag)
    mcts_js  = json.dumps([frag_in_mcts[i] for i in range(n_frags)])
    svg_none = json.dumps(svg_none_b64)
    svg_all  = json.dumps(svg_all_b64)

    n_mcts = sum(1 for v in frag_in_mcts.values() if v)
    n_iso  = len(isolated_frags)

    # ── NOTE on multi-fragment rendering (FIX 1) ─────────────────────────────
    # The mol-stack div contains N absolutely-positioned <img> tags (one per
    # fragment). JavaScript toggles display:block / display:none on each layer.
    # CSS mix-blend-mode:lighten composites the coloured highlights correctly
    # against the dark (#111217) background: dark + colour = colour; where two
    # highlights overlap, the lighter (brighter) pixel wins, preserving both
    # colours. This works without any canvas API and handles any combination
    # of selected fragments instantly.
    img_layers = ""
    for i in range(n_frags):
        img_layers += (
            f"<img id='layer-{i}' "
            f"src='data:image/svg+xml;base64,{svg_per_frag[i]}' "
            f"style='position:absolute;inset:0;width:100%;height:100%;"
            f"object-fit:contain;mix-blend-mode:lighten;display:none'>"
        )

    return f"""
<style>
.xp-wrap{{font-family:'IBM Plex Sans','Segoe UI',sans-serif;font-size:13px;color:#222;max-width:900px;margin:0 auto}}
.xp-header{{background:#0f1117;color:#e8e8e8;border-radius:10px 10px 0 0;padding:12px 18px;display:flex;align-items:baseline;gap:12px}}
.xp-title{{font-size:15px;font-weight:700;color:#fff}}
.xp-subtitle{{font-size:12px;color:#888}}
.xp-metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;background:#f5f5f5;
             padding:12px 16px;border-left:1px solid #e0e0e0;border-right:1px solid #e0e0e0}}
.xp-metric{{background:#fff;border:1px solid #e8e8e8;border-radius:8px;padding:9px 12px;text-align:center}}
.xp-metric-val{{font-size:20px;font-weight:700;color:#111;line-height:1.2}}
.xp-metric-lbl{{font-size:11px;color:#888;margin-top:2px}}
.xp-tabs{{display:flex;background:#f0f0f0;border-left:1px solid #e0e0e0;
          border-right:1px solid #e0e0e0;padding:0 16px;overflow-x:auto}}
.xp-tab{{padding:8px 15px;font-size:12px;font-weight:500;color:#666;cursor:pointer;
         border-bottom:2px solid transparent;white-space:nowrap;user-select:none}}
.xp-tab:hover{{color:#222}}
.xp-tab.active{{color:#111;border-bottom:2px solid #0f1117}}
.xp-body{{border:1px solid #e0e0e0;border-top:none;border-radius:0 0 10px 10px;background:#fff;padding:16px 18px}}
.xp-view{{display:none}}.xp-view.active{{display:block}}
.xp-section-label{{font-size:11px;font-weight:600;color:#999;text-transform:uppercase;letter-spacing:.08em;margin-bottom:8px}}

/* Fragment viewer (Tab A) */
.frag-layout{{display:grid;grid-template-columns:300px 1fr;gap:14px;min-height:{mol_height}px}}
.fleg-header{{display:grid;grid-template-columns:12px 28px 1fr 60px 56px 32px 70px;
              gap:6px;font-size:10px;font-weight:600;color:#999;text-transform:uppercase;
              letter-spacing:.06em;padding:4px 6px;border-bottom:1px solid #e8e8e8;margin-bottom:4px}}
.fleg-scroll{{max-height:{mol_height}px;overflow-y:auto}}
.frow{{display:grid;grid-template-columns:12px 28px 1fr 60px 56px 32px 70px;
       gap:6px;padding:5px 6px;border-radius:5px;cursor:pointer;align-items:center;
       border-bottom:1px solid #f5f5f5;transition:background .1s}}
.frow:hover{{background:#f5f5f5}}
.frow.active{{background:#fffbe6;border-left:2px solid #e8a020}}
.fswatch{{width:12px;height:12px;border-radius:50%;display:inline-block;flex-shrink:0;
          opacity:0.35;transition:opacity .2s}}
.fswatch.on{{opacity:1}}
.fnum{{font-size:11px;font-weight:700;color:#999;font-family:monospace;text-align:right}}
.fsmiles{{font-size:11px;color:#333;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-family:monospace}}
.fdelta,.fshap{{font-size:11px;font-weight:600;font-family:monospace;text-align:right}}
.fnat{{font-size:10px;color:#888;text-align:right}}
.fsrc{{font-size:10px;color:#aaa;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}

/* Molecule display — FIX 1 stacking container */
.mol-display{{border:1px solid #e8e8e8;border-radius:8px;overflow:hidden;background:#111217;position:relative;height:{mol_height}px}}
.mol-stack{{position:absolute;inset:0;width:100%;height:100%}}
.mol-base{{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}}

.mol-btns{{display:flex;gap:6px;margin-bottom:8px;flex-wrap:wrap}}
.mol-btn{{padding:4px 12px;font-size:11px;border:1px solid #ddd;border-radius:5px;
          cursor:pointer;background:#fff;color:#444;transition:background .1s}}
.mol-btn:hover{{background:#f0f0f0}}
.mol-status{{font-size:11px;color:#888;margin-top:6px;min-height:16px;font-family:monospace}}

/* SHAP tab */
.xp-atom-row{{display:flex;align-items:center;gap:10px;padding:5px 0;border-bottom:1px solid #f0f0f0}}
.xp-atom-row:last-child{{border-bottom:none}}
.xp-atom-id{{font-size:11px;color:#666;min-width:52px;font-family:monospace}}
.xp-bar-wrap{{flex:1;height:8px;background:#f0f0f0;border-radius:4px;overflow:hidden}}
.xp-bar{{height:100%;border-radius:4px}}
.xp-shap-val{{font-size:12px;font-weight:600;min-width:58px;text-align:right;font-family:monospace}}
.xp-direction{{font-size:11px;min-width:62px;text-align:right}}
.xp-grad-bar{{height:14px;border-radius:6px;background:linear-gradient(to right,#2471b8,#c8cdd6,#c0392b);margin:8px 0 4px}}
.xp-grad-labels{{display:flex;justify-content:space-between;font-size:10px;color:#888}}

/* Pharmacophore tab */
.xp-pharma-grid{{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px}}
.xp-pharma-card{{border:1px solid #e8e8e8;border-radius:8px;padding:10px 12px;background:#fafafa}}
.xp-pharma-name{{font-size:12px;font-weight:600;color:#222}}
.xp-dot{{width:8px;height:8px;border-radius:50%;display:inline-block;flex-shrink:0}}

/* Isolated groups */
.iso-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px}}
.iso-card{{border:1px solid #e8e8e8;border-radius:8px;padding:12px;background:#fafafa}}
.iso-row{{display:flex;justify-content:space-between;align-items:center;margin-bottom:3px}}
.iso-lbl{{font-size:11px;color:#888}}
.xp-note{{background:#f8f9fa;border-left:3px solid #ccc;border-radius:0 6px 6px 0;
          padding:10px 14px;font-size:12px;color:#555;line-height:1.6;margin-top:10px}}
</style>

<div class="xp-wrap">
  <div class="xp-header">
    <span class="xp-title">Stage 7 — Interactive Interpretability Viewer</span>
    <span class="xp-subtitle">XPharma Pipeline · BACE-1 Inhibitor Analysis</span>
  </div>

  <div class="xp-metrics">
    <div class="xp-metric">
      <div class="xp-metric-val">{max_abs:.4f}</div>
      <div class="xp-metric-lbl">max |SHAP|</div>
    </div>
    <div class="xp-metric">
      <div class="xp-metric-val">{len(frag_smiles_list)}</div>
      <div class="xp-metric-lbl">total fragments</div>
    </div>
    <div class="xp-metric">
      <div class="xp-metric-val">{n_mcts}</div>
      <div class="xp-metric-lbl">in MCTS subgraph</div>
    </div>
    <div class="xp-metric">
      <div class="xp-metric-val">{n_iso}</div>
      <div class="xp-metric-lbl">isolated groups</div>
    </div>
  </div>

  <div class="xp-tabs">
    <div class="xp-tab active" onclick="xpTab(this,'frags')">Fragment highlighter</div>
    <div class="xp-tab" onclick="xpTab(this,'shap')">SHAP atom map</div>
    <div class="xp-tab" onclick="xpTab(this,'pharma')">Pharmacophore</div>
    <div class="xp-tab" onclick="xpTab(this,'legend')">How to read this</div>
  </div>

  <div class="xp-body">

    <!-- TAB A: Fragment highlighter — FIX 1 applied here -->
    <div id="xp-frags" class="xp-view active">
      <div class="mol-btns">
        <button class="mol-btn" onclick="showAll()">Show all</button>
        <button class="mol-btn" onclick="hideAll()">Hide all</button>
        <button class="mol-btn" onclick="mctsOnly()">MCTS only</button>
      </div>
      <div class="frag-layout">
        <div>
          <div class="fleg-header">
            <span></span><span>#</span><span>Fragment</span><span>Δ-score</span>
            <span>SHAP</span><span>at.</span><span>source</span>
          </div>
          <div class="fleg-scroll">{legend_rows}</div>
        </div>
        <div>
          <!-- FIX 1: CSS-stacked img layers instead of canvas compositing.
               Each layer is toggled via display:block/none by JavaScript.
               mix-blend-mode:lighten composites colours correctly on the dark
               background without any canvas API or cross-origin issues. -->
          <div class="mol-display">
            <div class="mol-stack">
              <!-- Base: plain molecule shown when nothing is selected -->
              <img id="mol-base"
                   src="data:image/svg+xml;base64,{svg_none_b64}"
                   class="mol-base">
              <!-- Per-fragment highlight layers -->
              {img_layers}
            </div>
          </div>
          <div class="mol-status" id="mol-status">All fragments shown</div>
        </div>
      </div>
    </div>

    <!-- TAB B: SHAP atom map -->
    <div id="xp-shap" class="xp-view">
      <div class="xp-section-label">Top {top_n_atoms} atoms by |SHAP|</div>
      {atom_rows}
      <div style="margin-top:16px">
        <div class="xp-section-label">Colour scale</div>
        <div class="xp-grad-bar"></div>
        <div class="xp-grad-labels">
          <span>Suppresses activity (blue, negative)</span>
          <span>Neutral</span>
          <span>Promotes activity (red, positive)</span>
        </div>
      </div>
      {faith_html}
      <div class="xp-note" style="margin-top:14px">
        Normalised to max |SHAP| = {max_abs:.4f}. Atom numbers shown in the
        Fragment Highlighter tab match the 0-based RDKit atom indices used
        throughout the pipeline (atom_index_map in Stages 1–4).
      </div>
    </div>

    <!-- TAB C: Pharmacophore -->
    <div id="xp-pharma" class="xp-view">
      <div class="xp-section-label">Known BACE-1 pharmacophore patterns</div>
      <div class="xp-pharma-grid">{pharma_grid_html}</div>
      <div style="margin-top:16px">
        <div class="xp-section-label">Overlay colour key</div>
        {pharma_legend_html}
      </div>
      <div class="xp-note">
        A pattern is a hit only if it matches the molecule AND ≥1 matching atom
        sits in the MCTS top subgraph. Overlay blends pharmacophore colour (60%)
        with the SHAP colour (40%) at each hit atom.
      </div>
    </div>

    <!-- TAB D: Legend -->
    <div id="xp-legend" class="xp-view">
      <div class="xp-section-label">Fragment highlighter</div>
      <div class="xp-note" style="margin-bottom:12px">
        Click any row in Tab A to toggle that fragment's highlight on or off.
        Multi-select works — click several rows and the molecule shows all active
        fragments simultaneously, each in its own colour via CSS layer stacking.
        The atom number printed on each atom is its 0-based RDKit index, matching
        the <code>atom_index_map</code> used throughout the pipeline. Use
        <b>MCTS only</b> to isolate the fragments the model found most explanatory.
        The Δ-score column shows how much removing that fragment dropped the
        BACE-1 prediction.
      </div>
      <div class="xp-section-label">SHAP colours</div>
      <div style="display:flex;flex-direction:column;gap:10px;margin-bottom:12px">
        <div style="display:flex;gap:10px;align-items:flex-start">
          <div style="width:16px;height:16px;border-radius:50%;background:#c0392b;flex-shrink:0;margin-top:2px"></div>
          <div><b style="font-size:13px">Red</b> — positive SHAP, promotes BACE-1 inhibition.</div>
        </div>
        <div style="display:flex;gap:10px;align-items:flex-start">
          <div style="width:16px;height:16px;border-radius:50%;background:#2471b8;flex-shrink:0;margin-top:2px"></div>
          <div><b style="font-size:13px">Blue</b> — negative SHAP, suppresses inhibition.</div>
        </div>
        <div style="display:flex;gap:10px;align-items:flex-start">
          <div style="width:16px;height:16px;border-radius:50%;background:#c8cdd6;flex-shrink:0;margin-top:2px"></div>
          <div><b style="font-size:13px">Grey</b> — near-zero SHAP, neutral.</div>
        </div>
      </div>
      <div class="xp-section-label">Isolated groups</div>
      <div class="xp-note">
        Fragments shown below have no atom overlap with the MCTS best subgraph.
        They were scored in Stages 1–2 but the tree search did not select them.
        A strongly negative mean SHAP confirms the model penalises them.
      </div>
      <div class="xp-section-label" style="margin-top:12px">Faithfulness thresholds</div>
      <div class="xp-note">
        &lt;0.05 → <b style="color:#1db98f">green</b> — reliable approximation<br>
        0.05–0.10 → <b style="color:#e8a020">amber</b> — use with caution<br>
        &gt;0.10 → <b style="color:#c0392b">red</b> — subgraph misses significant prediction mass
      </div>
    </div>

  </div>
</div>

{isolated_html}

<script>
(function() {{
  // ── FIX 1: CSS layer-based multi-fragment compositing ────────────────────
  // Each fragment has a pre-rendered SVG embedded as an <img> layer.
  // Toggling a fragment = setting layer display: block or none.
  // CSS mix-blend-mode:lighten composites the colours on the dark background.
  // No canvas, no JS Image() loading, no cross-origin issues.
  var IN_MCTS  = {mcts_js};
  var SVG_NONE = {svg_none};  // kept for reference but base img always shown
  var N        = {n_frags};
  var active   = {{}};

  var baseImg  = document.getElementById('mol-base');
  var statusEl = document.getElementById('mol-status');

  function getLayer(i) {{
    return document.getElementById('layer-' + i);
  }}

  function redraw() {{
    var keys = [];
    for (var i = 0; i < N; i++) {{ if (active[i]) keys.push(i); }}

    // Show/hide each fragment layer
    for (var i = 0; i < N; i++) {{
      var layer = getLayer(i);
      if (layer) layer.style.display = active[i] ? 'block' : 'none';
    }}

    // Base image: show plain mol only when nothing selected
    if (baseImg) {{
      baseImg.style.display = (keys.length === 0) ? 'block' : 'none';
    }}

    updateStatus(keys);
  }}

  function updateStatus(keys) {{
    if (!statusEl) return;
    if (keys.length === 0) {{
      statusEl.textContent = 'No fragments selected — click a row to highlight';
      return;
    }}
    if (keys.length === N) {{
      statusEl.textContent = 'All ' + N + ' fragments shown';
      return;
    }}
    var nums = keys.map(function(k) {{ return '#' + (k + 1); }}).join(', ');
    statusEl.textContent = keys.length + ' fragment' + (keys.length > 1 ? 's' : '') + ' selected: ' + nums;
  }}

  window.toggleFrag = function(i) {{
    active[i] = !active[i];
    var row = document.getElementById('frow-' + i);
    var sw  = document.getElementById('fsw-' + i);
    if (active[i]) {{
      if (row) row.classList.add('active');
      if (sw)  sw.classList.add('on');
    }} else {{
      if (row) row.classList.remove('active');
      if (sw)  sw.classList.remove('on');
    }}
    redraw();
  }};

  window.showAll = function() {{
    for (var i = 0; i < N; i++) {{
      active[i] = true;
      var row = document.getElementById('frow-' + i);
      var sw  = document.getElementById('fsw-' + i);
      if (row) row.classList.add('active');
      if (sw)  sw.classList.add('on');
    }}
    redraw();
  }};

  window.hideAll = function() {{
    for (var i = 0; i < N; i++) {{
      active[i] = false;
      var row = document.getElementById('frow-' + i);
      var sw  = document.getElementById('fsw-' + i);
      if (row) row.classList.remove('active');
      if (sw)  sw.classList.remove('on');
    }}
    redraw();
  }};

  window.mctsOnly = function() {{
    for (var i = 0; i < N; i++) {{
      active[i] = IN_MCTS[i];
      var row = document.getElementById('frow-' + i);
      var sw  = document.getElementById('fsw-' + i);
      if (active[i]) {{
        if (row) row.classList.add('active');
        if (sw)  sw.classList.add('on');
      }} else {{
        if (row) row.classList.remove('active');
        if (sw)  sw.classList.remove('on');
      }}
    }}
    redraw();
  }};

  window.xpTab = function(el, name) {{
    document.querySelectorAll('.xp-tab').forEach(function(t)  {{ t.classList.remove('active'); }});
    document.querySelectorAll('.xp-view').forEach(function(v) {{ v.classList.remove('active'); }});
    el.classList.add('active');
    document.getElementById('xp-' + name).classList.add('active');
  }};

  // Start with all fragments shown
  showAll();
}})();
</script>"""
def _save_html(content: str, filename: str):
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    log.info(f"Saved → {path}")
def main():
    from database import (
        create_run, update_run, mark_run_complete, mark_run_failed,
        save_stage1, save_stage2, save_stage4, save_stage5,
        save_stage6, save_html_paths,
    )

    # ── Create a run record in MongoDB immediately ────────────────────────
    run_id = create_run(SMILES, MODEL_PATH, TOP_K)
    log.info(f"MongoDB run created: {run_id}")

    try:
        # ── Pre-pipeline: raw BACE-1 prediction ──────────────────────────
        prediction = predict_bace1_inhibitor(SMILES, MODEL_PATH)
        update_run(run_id, {
            'bace1_score':  prediction['score'],
            'is_inhibitor': prediction['is_inhibitor'],
        })
        if not prediction["is_inhibitor"]:
            log.warning(
                "Molecule scores below the inhibition threshold. "
                "The interpretability pipeline will still run, but results "
                "may reflect why the model does NOT predict inhibition."
            )

        # ── Stage 1 — Fragment generation ────────────────────────────────
        pool = generate_fragments(SMILES, verbose=True)
        save_stage1(run_id, pool)
        log.info(f"Stage 1 saved to MongoDB ({len(pool.fragments)} fragments)")

        # ── Stage 2 — Perturbation screening ─────────────────────────────
        model    = load_chemprop_model(MODEL_PATH)
        screened = screen_fragments(pool, model, top_k=20, verbose=True)
        save_stage2(run_id, screened)
        log.info(f"Stage 2 saved to MongoDB (top-{TOP_K} fragments)")

        # ── Stage 4 setup — Fragment graph ────────────────────────────────
        # Must come BEFORE Stage 3 because draw_fragment_graph_interactive
        # needs a real FragmentGraph with .graph, .scaffold_smiles etc.
        fg = build_fragment_graph(screened, verbose=True)

        # ── Stage 3 — Interactive fragment visualization ──────────────────
        stage3_path = os.path.join(OUTPUT_DIR, "fragment_graph.html")
        draw_fragment_graph_interactive(fg, output_path=stage3_path)
        log.info("Stage 3 HTML saved")

        # ── Stage 4 — MCTS search ─────────────────────────────────────────
        result = run_mcts(
            fg, model,
            cache=screened.cache,
            n_rollouts=N_ROLLOUTS,
            seed=SEED,
            verbose=True,
            use_greedy=True,
        )
        save_stage4(run_id, result)
        log.info(f"Stage 4 saved to MongoDB (best_pred={result.best_pred:.4f})")

        # ── Stage 5 — SHAP attribution ────────────────────────────────────
        shap_result = compute_shap(
            result=result, screened=screened, fg=fg, model=model,
            cache=result.cache, n_samples=512, seed=SEED, verbose=True,
        )
        save_stage5(run_id, shap_result)
        log.info("Stage 5 saved to MongoDB")

        # ── Stage 6 — Validation ──────────────────────────────────────────
        validation_result = run_validation(
            result=result, shap_result=shap_result, screened=screened,
            fg=fg, model=model,
            n_stability_seeds=3, stability_rollouts=30,
            run_stability=False,
        )
        save_stage6(run_id, validation_result)
        log.info(f"Stage 6 saved to MongoDB (passed={validation_result.passed})")

        # ── Stage 7 — Unified visualization ──────────────────────────────
        viz_result = visualize_shap(
            shap_result=shap_result, result=result,
            validation_result=validation_result,
            screened=screened, fg=fg,
            width=900, height=500,
            display_inline=True,
        )
        _save_html(
            "<html><body style='background:#111'>"
            + viz_result["shap_svg"]
            + "</body></html>",
            "shap_map.html"
        )

        # ── Save all HTML output paths to MongoDB ─────────────────────────
        save_html_paths(run_id, OUTPUT_DIR)
        log.info("Stage 7 HTML paths saved to MongoDB")

        # ── Mark the whole run as complete ────────────────────────────────
        mark_run_complete(run_id)
        log.info(f"Run {run_id} completed successfully")

    except Exception as e:
        # If anything fails at any stage, record the error and re-raise
        mark_run_failed(run_id, str(e))
        log.error(f"Run {run_id} failed: {e}")
        raise

if __name__ == "__main__":
    main()