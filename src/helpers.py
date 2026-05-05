import random
import numpy as np 
# ─────────────────────────────────────────────
# AMINO ACID PROPERTIES  (5 physicochemical descriptors per AA)
# Based on Atchley et al. 2005 factor scores
# ─────────────────────────────────────────────
ATCHLEY = {
    'A': [-0.591, -1.302, -0.733,  1.570, -0.146],
    'C': [-1.343,  0.465, -0.862, -1.020, -0.255],
    'D': [ 1.050,  0.302, -3.656, -0.259, -3.242],
    'E': [ 1.357, -1.453,  1.477,  0.113, -0.837],
    'F': [-1.006, -0.590,  1.891, -0.397,  0.412],
    'G': [-0.384,  1.652,  1.330,  1.045,  2.064],
    'H': [ 0.336, -0.417, -1.673, -1.474, -0.078],
    'I': [-1.239, -0.547,  2.131,  0.393,  0.816],
    'K': [ 1.831, -0.561,  0.533, -0.277,  1.648],
    'L': [-1.019, -0.987, -1.505,  1.266, -0.912],
    'M': [-0.663, -1.524,  2.219, -1.005,  1.212],
    'N': [ 0.945,  0.828,  1.299, -0.169,  0.933],
    'P': [ 0.189,  2.081, -1.628,  0.421, -1.392],
    'Q': [ 0.931, -0.179, -3.005, -0.503, -1.853],
    'R': [ 1.538, -0.055,  1.502,  0.440,  2.897],
    'S': [-0.228,  1.399, -4.760,  0.670, -2.647],
    'T': [-0.032,  0.326,  2.213,  0.908,  1.313],
    'V': [-1.337, -0.279, -0.544,  1.242, -1.262],
    'W': [-0.595,  0.009,  0.672, -2.128, -0.184],
    'Y': [ 0.260,  0.830,  3.097, -0.838,  1.512],
}
 
VALID_AA = set(ATCHLEY.keys())
STANDARD_LENGTH = 20    # pad/truncate CDR3 to this length

# Separate length constants for CDR3 (~15 aa) and short peptides (~9 aa MHC epitopes)
CDR3_LENGTH    = 20   # pad/truncate CDR3 to this length
PEPTIDE_LENGTH = 15   # pad/truncate antigen peptide to this length


def is_valid_cdr3(seq: str) ->bool:
    """    
        Check if CDR3 contains only standard aminoacids
    """

    return bool(seq) and all(aa in VALID_AA for aa in str(seq).upper())

def shuffle_cdr3(seq: str, rng: random.Random) -> str:
    """Shuffle amino acids within a CDR3 to generate negatives."""
    lst = list(seq.upper())
    rng.shuffle(lst)
    return "".join(lst)
 
# def encode_cdr3(seq: str, length: int = STANDARD_LENGTH) -> np.ndarray:
#     """
#     Encode CDR3 as a fixed-length vector using Atchley factors.
#     Each position → 5 values; total = length * 5 features.
#     Pads with zeros or truncates to `length`.
#     """
#     seq = seq.upper()[:length]
#     vec = []
#     for aa in seq:
#         vec.extend(ATCHLEY.get(aa, [0.0]*5))
#     # Zero-pad if shorter than length
#     pad = length - len(seq)
#     vec.extend([0.0] * 5 * pad)
#     return np.array(vec, dtype=np.float32)
 

def encode_sequence(seq: str, length: int) -> np.ndarray:
    """
    Encode an amino acid sequence as a fixed-length vector using Atchley factors.
    Each position → 5 values; total = length * 5 features.
    Pads with zeros or truncates to `length`.

    Works for both CDR3 (length=CDR3_LENGTH) and peptides (length=PEPTIDE_LENGTH).
    """
    seq = seq.upper()[:length]
    vec = []
    for aa in seq:
        vec.extend(ATCHLEY.get(aa, [0.0] * 5))
    # Zero-pad if shorter than length
    pad = length - len(seq)
    vec.extend([0.0] * 5 * pad)
    return np.array(vec, dtype=np.float32)
def kmer_freq(seq: str, k: int = 2) -> dict:
    """Compute k-mer frequency dictionary for a sequence."""
    seq = seq.upper()
    n = len(seq)
    freq = {}
    for i in range(n - k + 1):
        km = seq[i:i+k]
        if all(aa in VALID_AA for aa in km):
            freq[km] = freq.get(km, 0) + 1
    total = max(sum(freq.values()), 1)
    return {km: cnt/total for km, cnt in freq.items()}
 
 
def build_kmer_matrix(seqs: list, k: int = 2) -> np.ndarray:
    """Build a kmer frequency matrix from a list of sequences."""
    # Collect all kmers
    all_kmers = set()
    freq_list = []
    for seq in seqs:
        f = kmer_freq(seq, k)
        freq_list.append(f)
        all_kmers.update(f.keys())
    all_kmers = sorted(all_kmers)
    mat = np.zeros((len(seqs), len(all_kmers)), dtype=np.float32)
    kmer_idx = {km: i for i, km in enumerate(all_kmers)}
    for row, f in enumerate(freq_list):
        for km, val in f.items():
            if km in kmer_idx:
                mat[row, kmer_idx[km]] = val
    return mat, all_kmers
 
def encode_sequence_full(seq: str, length: int) -> np.ndarray:
    """
    Combine Atchley positional encoding + 2-mer frequencies for a single sequence.
    Returns a 1D vector of shape (length*5 + n_2mers,).
    """
    atch = encode_sequence(seq, length)
    freq = kmer_freq(seq, k=2)
    # Use all 400 possible AA 2-mers as fixed vocab for consistency
    all_2mers = [a + b for a in sorted(VALID_AA) for b in sorted(VALID_AA)]
    kmer_vec = np.array([freq.get(km, 0.0) for km in all_2mers], dtype=np.float32)
    return np.concatenate([atch, kmer_vec])