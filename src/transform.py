import pandas as pd
import random
import numpy as np
from src.helpers import is_valid_cdr3, shuffle_cdr3, encode_sequence_full, build_kmer_matrix, encode_sequence
from sklearn.preprocessing import LabelEncoder

# Separate length constants for CDR3 (~15 aa) and short peptides (~9 aa MHC epitopes)
CDR3_LENGTH    = 20   # pad/truncate CDR3 to this length
PEPTIDE_LENGTH = 15   # pad/truncate antigen peptide to this length



def load_vdjdb(path: str) -> pd.DataFrame:
    """
    Load a vdjdb TSV file and return relevant TRB rows
    """

    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = df.columns.str.strip()
    print(f"[INFO] Loaded {len(df)} rows. Columns: {list(df.columns)}")

    ## ----------------------Detect CDR3 columns-------------------------------##
    
    cdr3_candidates = [c for c in df.columns if 'cdr3' in c.lower()]

    if not cdr3_candidates:
        raise ValueError("No CDR3 column found")

    cdr3_col = cdr3_candidates[0]
    print(f"[INFO] Using CDR3 column: '{cdr3_col}'")

    ##--------------------------Detect Antigen columns-----------------------

    ag_candidates = [c for c in df.columns if "antigen" in c.lower() and "gene" not in c.lower()]
    if not ag_candidates:
        ag_candidates = [c for c in df.columns if "epitope" in c.lower()]
    if not ag_candidates:
        raise ValueError("No antigen/epitope column found.")
    ag_col = ag_candidates[0]
    print(f"[INFO] Using antigen column: '{ag_col}'")



    gene_col = next((c for c in df.columns if c.lower() == 'gene'), None)
    if gene_col :
        before = len(df)
        df = df[df[gene_col].str.upper().str.contains("TRB", na = False)]
        print(f"[INFO] Filtered to TRB: {before} → {len(df)} rows")

    print (f"[INFO] Before class I filtering {len(df)}" )
    df =  df[df['MHC class'] == 'MHCI']
    print (f"[INFO] after filtering classI {len(df)}")
    #df = df.rename(columns = {cdr3_col: 'cdr3', ag_col: 'antigen'})
    #df =df [["cdr3", "antigen"]].dropna()
    df= df[df['Gene']=='TRB'][['CDR3','Epitope','V','J']].rename(
    columns={'CDR3':'cdr3','Epitope':'antigen','V':'v_gene','J':'j_gene'}
)


    ###--------------------------Keep only valid sequences--------------------------------------

    valid_mask = df['cdr3'].apply(is_valid_cdr3)
    print (f"[INFO] Valid CDR43 sequences: {valid_mask.sum()}/{len(df)}")

    return df



def generate_mismatched_negatives_v2(pos_df, neg_ratio=1, seed=42):
    rng = random.Random(seed)

    true_pairs = set(zip(pos_df["cdr3"], pos_df["antigen"]))
    all_antigens = pos_df["antigen"].unique().tolist()

    vj_map = pos_df.groupby(["v_gene", "j_gene"])["antigen"].apply(set).to_dict()

    rows = pos_df[["cdr3", "v_gene", "j_gene"]].to_dict("records")

    negs = []
    target = len(pos_df) * neg_ratio
    i = 0

    while len(negs) < target and i < target * 30:
        row = rows[i % len(rows)]

        cdr3, v, j = row["cdr3"], row["v_gene"], row["j_gene"]

        antigen = rng.choice(all_antigens)

        # avoid true positives + known V/J associations
        if (cdr3, antigen) not in true_pairs:
            if antigen not in vj_map.get((v, j), set()):
                negs.append({
                    "cdr3": cdr3,
                    "v_gene": v,
                    "j_gene": j,
                    "antigen": antigen,
                    "label": 0
                })

        i += 1

    return pd.DataFrame(negs)

def mutate_cdr3(seq, rng):
    amino_acids = list("ACDEFGHIKLMNPQRSTVWY")
    seq = list(seq)

    # mutate 1–2 positions
    for _ in range(rng.randint(1, 2)):
        i = rng.randint(0, len(seq)-1)
        seq[i] = rng.choice(amino_acids)

    return "".join(seq)


def generate_weak_negatives(pos_df, n, seed=42):
    import random
    rng = random.Random(seed)

    pos_set = set(pos_df["cdr3"])
    rows = pos_df.to_dict("records")

    negs = []
    i = 0

    while len(negs) < n and i < n * 20:
        row = rows[i % len(rows)]

        mutated = mutate_cdr3(row["cdr3"], rng)

        if mutated not in pos_set:
            negs.append({
                "cdr3": mutated,
                "v_gene": row["v_gene"],
                "j_gene": row["j_gene"],
                "antigen": row["antigen"],
                "label": 0
            })

        i += 1

    return pd.DataFrame(negs)

def generate_random_negatives(pos_df, n, seed=42):
    import random
    rng = random.Random(seed)

    all_cdr3 = pos_df["cdr3"].tolist()
    all_antigens = pos_df["antigen"].unique().tolist()
    true_pairs = set(zip(pos_df["cdr3"], pos_df["antigen"]))

    negs = []
    while len(negs) < n:
        cdr3 = rng.choice(all_cdr3)
        antigen = rng.choice(all_antigens)

        if (cdr3, antigen) not in true_pairs:
            row = pos_df[pos_df["cdr3"] == cdr3].iloc[0]
            negs.append({
                "cdr3": cdr3,
                "v_gene": row["v_gene"],
                "j_gene": row["j_gene"],
                "antigen": antigen,
                "label": 0
            })

    return pd.DataFrame(negs)
 

# def featurize(seqs: list) -> np.ndarray:
#     """Combine Atchley + 2-mer features into a single matrix."""
#     atch = np.array([encode_cdr3(s) for s in seqs])
#     kmat, _ = build_kmer_matrix(seqs, k=2)
#     return np.hstack([atch, kmat])


# def featurize_with_vj(df):
#     """
#     df must have columns: cdr3, v_gene, j_gene
#     Returns concatenated feature matrix: Atchley + 2-mer + V one-hot + J one-hot
#     """
#     # --- CDR3 features (your existing encoding) ---
#     X_cdr3 = featurize(df["cdr3"].tolist())          # shape: (n, ~500)

#     # --- V gene: one-hot encoding ---
#     # Strip allele suffix for family-level grouping (optional)
#     # TRBV19*01 → TRBV19  (reduces sparsity, keeps biological meaning)
#     v_family = df["v_gene"].str.extract(r"(TRBV[\d-]+)")[0].fillna("unknown")
    
#     le_v = LabelEncoder()
#     v_int = le_v.fit_transform(v_family)
    
#     # One-hot (best for RF/SVM; label int works too for tree models)
#     from sklearn.preprocessing import OneHotEncoder
#     ohe_v = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
#     X_v = ohe_v.fit_transform(v_int.reshape(-1, 1))  # shape: (n, n_V_genes)

#     # --- J gene: one-hot encoding ---
#     j_family = df["j_gene"].str.extract(r"(TRBJ[\d-]+)")[0].fillna("unknown")
    
#     le_j = LabelEncoder()
#     j_int = le_j.fit_transform(j_family)
    
#     ohe_j = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
#     X_j = ohe_j.fit_transform(j_int.reshape(-1, 1))  # shape: (n, n_J_genes)

#     # --- Concatenate all blocks ---
#     X_combined = np.hstack([X_cdr3, X_v, X_j])       # shape: (n, ~574)
#     print(f"Feature dims — CDR3: {X_cdr3.shape[1]}, V: {X_v.shape[1]}, J: {X_j.shape[1]}, Total: {X_combined.shape[1]}")
    
#     return X_combined, ohe_v, ohe_j


    # ─────────────────────────────────────────────
# NEGATIVE GENERATION
# ─────────────────────────────────────────────
 
def generate_negatives(pos_df: pd.DataFrame,
                       neg_ratio: int = 1,
                       seed: int = 42) -> pd.DataFrame:
    """
    Generate negative samples by shuffling CDR3 amino acids.
    The paired antigen peptide sequence is KEPT as-is — the negative
    signal comes from the shuffled CDR3 not matching the peptide,
    which is biologically meaningful for pair-based encoding.
 
    Ensures no shuffled CDR3 accidentally matches a real positive CDR3.
    """
    rng = random.Random(seed)
    pos_cdr3_set = set(pos_df["cdr3"].tolist())
 
    n_neg = len(pos_df) * neg_ratio
    negatives = []
    attempts = 0
    max_attempts = n_neg * 20
 
    source_rows = pos_df[["cdr3", "antigen"]].values.tolist()
    idx = 0
 
    while len(negatives) < n_neg and attempts < max_attempts:
        cdr3, antigen = source_rows[idx % len(source_rows)]
        shuffled_cdr3 = shuffle_cdr3(cdr3, rng)
 
        already_neg = shuffled_cdr3 in {n[0] for n in negatives}
        if shuffled_cdr3 not in pos_cdr3_set and not already_neg:
            # Keep real antigen peptide — model must learn CDR3 doesn't fit it
            negatives.append((shuffled_cdr3, antigen))
 
        idx += 1
        attempts += 1
 
    neg_df = pd.DataFrame(negatives, columns=["cdr3", "antigen"])
    print(f"[INFO] Generated {len(neg_df)} negatives "
          f"(shuffled CDR3 + original peptide pairs).")
    return neg_df
 
def featurize_pairs(cdr3_seqs: list[str], peptide_seqs: list[str]) -> np.ndarray:
    """
    Encode CDR3-peptide pairs as concatenated feature vectors.

    For each sample:
        [CDR3_atchley (CDR3_LENGTH*5) | CDR3_2mer (400) |
         peptide_atchley (PEPTIDE_LENGTH*5) | peptide_2mer (400)]

    This encodes BOTH interacting sequences so the model can learn
    physicochemical complementarity between CDR3 and antigen peptide.

    Returns
    -------
    X : np.ndarray, shape (n_samples, CDR3_LENGTH*5 + 400 + PEPTIDE_LENGTH*5 + 400)
    """
    assert len(cdr3_seqs) == len(peptide_seqs), \
        "CDR3 and peptide lists must have the same length"

    print(f"[INFO] Encoding {len(cdr3_seqs)} CDR3-peptide pairs...")
    print(f"       CDR3 feature dim    : {CDR3_LENGTH * 5 + 400}")
    print(f"       Peptide feature dim : {PEPTIDE_LENGTH * 5 + 400}")

    cdr3_features    = np.array([encode_sequence_full(s, CDR3_LENGTH)    for s in cdr3_seqs])
    peptide_features = np.array([encode_sequence_full(s, PEPTIDE_LENGTH) for s in peptide_seqs])

    X = np.hstack([cdr3_features, peptide_features])
    print(f"       Combined feature dim: {X.shape[1]}")
    return X

