from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    matthews_corrcoef, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, RocCurveDisplay
)
from sklearn.multiclass import OneVsRestClassifier
import matplotlib.pyplot as plt
import matplotlib
import xgboost as xgb
import os


def evaluate_binary(y_true, y_pred, y_prob, model_name: str, out_dir: str):
    """Print and save binary classification metrics."""
    print(f"\n{'='*50}")
    print(f"  {model_name}  —  BINARY")
    print(f"{'='*50}")
    print(classification_report(y_true, y_pred, target_names=["Negative", "Positive"]))
    mcc = matthews_corrcoef(y_true, y_pred)
    roc  = roc_auc_score(y_true, y_prob)
    prc  = average_precision_score(y_true, y_prob)
    print(f"  ROC-AUC : {roc:.4f}")
    print(f"  PR-AUC  : {prc:.4f}")
    print(f"  MCC     : {mcc:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["Neg", "Pos"]).plot(ax=axes[0], colorbar=False)
    axes[0].set_title(f"{model_name} — Confusion Matrix")
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=axes[1], name=model_name)
    axes[1].set_title(f"{model_name} — ROC Curve (AUC={roc:.3f})")
    plt.tight_layout()
    path = os.path.join(out_dir, f"{model_name}_binary.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  [Saved] {path}")
    return {"model": model_name, "task": "binary", "ROC-AUC": roc, "PR-AUC": prc, "MCC": mcc}


def evaluate_multiclass(y_true, y_pred, y_prob, classes, model_name: str, out_dir: str):
    """Print and save multi-class metrics."""
    print(f"\n{'='*50}")
    print(f"  {model_name}  —  MULTI-CLASS")
    print(f"{'='*50}")
    print(classification_report(y_true, y_pred, target_names=classes))
    mcc = matthews_corrcoef(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro")

    try:
        roc = roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
    except Exception:
        roc = float("nan")

    print(f"  ROC-AUC (macro OvR): {roc:.4f}")
    print(f"  F1-macro            : {f1_macro:.4f}")
    print(f"  MCC                 : {mcc:.4f}")

    fig, ax = plt.subplots(figsize=(max(6, len(classes)), max(5, len(classes))))
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(ax=ax, colorbar=False, xticks_rotation=45)
    ax.set_title(f"{model_name} — Multi-class Confusion Matrix")
    plt.tight_layout()
    path = os.path.join(out_dir, f"{model_name}_multiclass.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  [Saved] {path}")
    return {"model": model_name, "task": "multiclass", "ROC-AUC": roc, "F1-macro": f1_macro, "MCC": mcc}
