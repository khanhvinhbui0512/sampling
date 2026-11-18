"""Candidate-level Gumbel-top-k and online molecular archive/MMR selection.

References: https://proceedings.mlr.press/v97/kool19a.html and
https://doi.org/10.1145/290941.291025.
Gumbel-top-k here samples tokens within a VGR candidate pool, not entire sequences.
"""

from collections import deque
import math

import torch


def gumbel_top_k(logits, k, temperature=1.0, mask_id=None):
    """Plackett-Luce token samples without replacement, restricted to finite logits."""
    if temperature < 0 or not math.isfinite(temperature):
        raise ValueError("temperature must be finite and nonnegative")
    if int(k) != k or k < 0:
        raise ValueError("k must be a nonnegative integer")
    scores = logits.detach().double().clone()
    if scores.ndim != 1 or torch.isnan(scores).any() or torch.isposinf(scores).any():
        raise ValueError("Expected one vector of finite or negative-infinite logits")
    if mask_id is not None:
        scores[int(mask_id)] = -math.inf
    count = min(int(k), int(torch.isfinite(scores).sum()))
    if not count:
        return []
    if temperature > 0:
        scores /= temperature
        uniform = torch.rand_like(scores).clamp(min=torch.finfo(torch.float64).tiny,
                                               max=1 - torch.finfo(torch.float64).eps)
        scores -= (-uniform.log()).log()
    return scores.topk(count).indices.tolist()


class MoleculeArchive:
    """Global-per-run canonical memory and a bounded recent fingerprint archive.

    Candidate selection first enforces pass95, then prefers unseen canonical
    molecules, then maximizes lambda*QED - (1-lambda)*max_archive_Tanimoto.
    Zero capacity keeps all fingerprints. Canonical memory is never evicted.
    """

    def __init__(self, mmr_lambda=0.5, capacity=2048, radius=2, fp_bits=2048):
        from rdkit.Chem import rdFingerprintGenerator

        if not 0 <= mmr_lambda <= 1:
            raise ValueError("mmr_lambda must be in [0, 1]")
        if capacity < 0 or int(capacity) != capacity:
            raise ValueError("capacity must be a nonnegative integer")
        self.mmr_lambda = float(mmr_lambda)
        self.seen = set()
        self.fingerprints = deque(maxlen=capacity or None)
        self.generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=fp_bits, includeChirality=True,
        )

    def fingerprint(self, canonical):
        from rdkit import Chem

        molecule = Chem.MolFromSmiles(canonical)
        if molecule is None:
            raise ValueError(f"Invalid canonical SMILES in candidate metadata: {canonical!r}")
        return self.generator.GetFingerprint(molecule)

    def similarity(self, fingerprint):
        from rdkit import DataStructs

        if not self.fingerprints:
            return 0.0
        return max(DataStructs.BulkTanimotoSimilarity(fingerprint, list(self.fingerprints)))

    def select(self, rows):
        if not rows:
            raise ValueError("Cannot select from an empty candidate pool")
        eligible = {}
        for row in rows:
            if row.get("valid") and row.get("pass95") and row.get("canonical_smiles"):
                eligible.setdefault(row["canonical_smiles"], row)
        unseen = {canonical: row for canonical, row in eligible.items() if canonical not in self.seen}
        pool = unseen or eligible
        if pool:
            ranked = []
            for canonical, row in pool.items():
                fingerprint = self.fingerprint(canonical)
                similarity = self.similarity(fingerprint)
                score = self.mmr_lambda * float(row["qed"]) - (1 - self.mmr_lambda) * similarity
                ranked.append((score, float(row["qed"]), row, fingerprint, similarity))
            score, _, chosen, fingerprint, similarity = max(ranked, key=lambda item: item[:2])
            canonical = chosen["canonical_smiles"]
            duplicate = canonical in self.seen
            if not duplicate:
                self.seen.add(canonical)
                self.fingerprints.append(fingerprint)
        else:
            valid = [row for row in rows if row.get("valid")]
            chosen = max(valid or rows, key=lambda row: (float(row.get("reward", 0)), float(row.get("qed", 0))))
            score, similarity, duplicate = None, None, False
        result = dict(chosen)
        result["stats"] = dict(chosen["stats"])
        result["selection"] = {
            "strategy": "archive_mmr", "mmr_score": score, "archive_similarity": similarity,
            "archive_duplicate": duplicate, "pass95_pool_empty": not bool(eligible),
            "eligible_unique_candidates": len(eligible), "unseen_pass95_candidates": len(unseen),
            "archive_unique_size": len(self.seen), "fingerprint_archive_size": len(self.fingerprints),
        }
        return result
