"""BLOSUM62 substitution matrix for conservation-aware AA soft targets (P2-1).

Source: NCBI BLOSUM62 (https://ftp.ncbi.nlm.nih.gov/blast/matrices/BLOSUM62),
embedded verbatim 2026-12-16 to avoid a biopython runtime dependency (the
foldtree2/alphafold conda envs ship incomplete Bio installs). The matrix
covers the 20 standard AAs; B/Z/X/* columns of the NCBI file are dropped.

AA_ORDER is the canonical column order of the datasets' 20-dim AA one-hot
(derived from the aaprop CSV via PDB2PyG.aaindex): ARNDCQEGHILKMFPSTWYV.
"""

import torch
from torch import Tensor

AA_ORDER = 'ARNDCQEGHILKMFPSTWYV'

# BLOSUM62 scores in AA_ORDER order: BLOSUM62_GRID[i][j] = score(AA_ORDER[i], AA_ORDER[j])
BLOSUM62_GRID = [
	[4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
	[-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
	[-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
	[-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
	[0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
	[-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
	[-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
	[0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
	[-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
	[-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
	[-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
	[-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
	[-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
	[-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
	[-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
	[1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
	[0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
	[-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
	[-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
	[0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
]

_soft_cache = {}


def soft_target_matrix(temperature: float = 3.0, aa_order: str = AA_ORDER,
			 device=None) -> Tensor:
	"""Row-normalized soft AA target distribution from BLOSUM62 scores.

	Row i (true AA aa_order[i]) gets mass proportional to exp(score(i, j) / T):
	the true AA keeps the plurality, biochemically similar AAs share the rest.
	Higher T -> flatter (more conservative) targets. Returns a (20, 20) float
	tensor whose rows sum to 1, indexed by the AA one-hot column order.
	"""
	if temperature <= 0:
		raise ValueError(f"temperature must be > 0, got {temperature}")
	if aa_order != AA_ORDER:
		raise ValueError("aa_order must match the dataset one-hot column order (AA_ORDER)")
	key = (round(float(temperature), 6), str(device))
	if key in _soft_cache:
		return _soft_cache[key]
	grid = torch.tensor(BLOSUM62_GRID, dtype=torch.float32)
	soft = torch.exp(grid / float(temperature))
	soft = soft / soft.sum(dim=1, keepdim=True)
	if device is not None:
		soft = soft.to(device)
	_soft_cache[key] = soft
	return soft
