import torch
import os
import random
import numpy as np
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from tqdm import tqdm

def seed_set(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def get_consistent_splits(dataset_size, test_size=0.1, val_size=0.1, seed=42):
    indices = np.arange(dataset_size)

    # 1. Split Train+Val vs Test
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, shuffle=True
    )

    # 2. Split Train vs Val
    real_val_size = val_size / (1 - test_size)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=real_val_size, random_state=seed, shuffle=True
    )

    return train_idx, val_idx, test_idx

def create_gnn_dataloaders(dataset, split_idxs, batch_size=128):
    train_idx, val_idx, test_idx = split_idxs

    train_loader = DataLoader(dataset[train_idx], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset[val_idx], batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(dataset[test_idx], batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader

def prepare_xgboost_data(dataframe, target_cols=['gap', 'mu', 'u0'], split_idxs=None, cache_path="./processed_data/xgb_cache.npz"):
    """
    Checks for cached .npz file. If found, loads it.
    If not, computes fingerprints (slow), saves cache, and returns.
    """

    # --- CACHE HIT: Load if exists ---
    if os.path.exists(cache_path):
        print(f"Loading XGBoost data from cache: {cache_path}")
        data = np.load(cache_path)
        return (data['X_train'], data['y_train']), \
               (data['X_val'], data['y_val']), \
               (data['X_test'], data['y_test'])

    # --- CACHE MISS: Compute ---
    print(f"Generating XGBoost Data (No cache found at {cache_path})...")

    train_idx, val_idx, test_idx = split_idxs
    mfgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    def smile_to_fp(smile):
        mol = Chem.MolFromSmiles(smile)
        if mol is None: return np.zeros((2048,), dtype=np.uint8)
        # return as float32 for XGBoost
        return np.array(mfgen.GetFingerprint(mol), dtype=np.float32)

    X = np.array([smile_to_fp(s) for s in tqdm(dataframe['smiles'], desc="Fingerprinting")])

    # Get Targets (Matrix)
    y = dataframe[target_cols].values.astype(np.float32)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # --- SAVE CACHE ---
    print(f"Saving cache to {cache_path}...")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
