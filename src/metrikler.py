"""HAM10000 klinik ve cok sinifli model degerlendirme metrikleri."""

import numpy as np

from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    log_loss,
    auc,
)


def guvenli_bol(a, b):
    return a / b if b else float("nan")


def ece_hesapla(y_true, p, n_bins=10):
    """Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true)
    p = np.asarray(p)

    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        if i == 0:
            mask = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            mask = (p > bins[i]) & (p <= bins[i + 1])

        if mask.any():
            observed = y_true[mask].mean()
            predicted = p[mask].mean()

            ece += mask.mean() * abs(observed - predicted)

    return float(ece)


def klinik_rapor(y_true, p, esik=0.5):
    """Ikili klinik degerlendirme metrikleri."""
    y_true = np.asarray(y_true)
    p = np.asarray(p)

    yhat = (p >= esik).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, yhat, labels=[0, 1]
    ).ravel()

    iki_sinif = len(np.unique(y_true)) == 2

    roc_auc = (
        roc_auc_score(y_true, p)
        if iki_sinif else float("nan")
    )

    ap = (
        average_precision_score(y_true, p)
        if iki_sinif else float("nan")
    )

    if iki_sinif:
        precision, recall, _ = precision_recall_curve(
            y_true, p
        )
        pr_auc_trapezoidal = auc(recall, precision)
    else:
        pr_auc_trapezoidal = float("nan")

    return {
        "roc_auc": roc_auc,
        "pr_auc": ap,
        "average_precision": ap,
        "pr_auc_trapezoidal": pr_auc_trapezoidal,
        "brier": brier_score_loss(y_true, p),
        "ece": ece_hesapla(y_true, p),
        "esik": esik,
        "duyarlilik": guvenli_bol(tp, tp + fn),
        "ozgulluk": guvenli_bol(tn, tn + fp),
        "ppv": guvenli_bol(tp, tp + fp),
        "npv": guvenli_bol(tn, tn + fn),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def cok_sinifli_rapor(y_true, y_pred, num_classes=7):
    """Cok sinifli siniflandirma metrikleri."""
    labels = np.arange(num_classes)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "macro_precision": precision_score(
            y_true, y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_true, y_pred,
            labels=labels,
            average="macro",
            zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, y_pred,
            labels=labels,
            average="weighted",
            zero_division=0
        ),
    }


def melanoma_raporu(
    y_true, y_prob, melanoma_idx=4, esik=0.5
):
    """Melanom icin one-vs-rest klinik degerlendirme."""
    y_binary = (
        np.asarray(y_true) == melanoma_idx
    ).astype(int)

    p = np.asarray(y_prob)[:, melanoma_idx]

    return klinik_rapor(y_binary, p, esik)


def temperature_scaling(y_prob, temperature):
    """Ogrenilmis sicaklik parametresini uygular."""
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature pozitif olmalidir.")

    y_prob = np.asarray(y_prob, dtype=float)

    log_prob = np.log(
        np.clip(y_prob, 1e-12, 1.0)
    )

    return softmax(
        log_prob / temperature,
        axis=1
    )


def kalibrasyon_raporu(
    y_true, y_prob, melanoma_idx=4
):
    """Cok sinifli NLL ve melanom kalibrasyon metrikleri."""
    y_prob = np.asarray(y_prob)
    y_binary = (
        np.asarray(y_true) == melanoma_idx
    ).astype(int)

    p = y_prob[:, melanoma_idx]

    return {
        "multiclass_nll": log_loss(
            y_true,
            y_prob,
            labels=np.arange(y_prob.shape[1])
        ),
        "melanoma_brier": brier_score_loss(
            y_binary, p
        ),
        "melanoma_ece": ece_hesapla(
            y_binary, p
        ),
    }


def youden_esik(y_true, p):
    """Dogrulama kumesinden Youden J esigi belirler."""
    if len(np.unique(y_true)) != 2:
        raise ValueError("Iki sinif da bulunmalidir.")

    fpr, tpr, thresholds = roc_curve(y_true, p)

    valid = np.isfinite(thresholds)
    scores = tpr[valid] - fpr[valid]

    return float(
        thresholds[valid][np.argmax(scores)]
    )


def net_benefit(y_true, p, esik):
    """Decision Curve Analysis net fayda hesabi."""
    if not 0 < esik < 1:
        raise ValueError("Esik 0 ile 1 arasinda olmalidir.")

    y_true = np.asarray(y_true)
    p = np.asarray(p)

    y_pred = (p >= esik).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    n = len(y_true)

    return float(
        tp / n - (fp / n) * (esik / (1 - esik))
    )


def karar_egrisi(y_true, p, thresholds=None):
    """Model, treat-all ve treat-none net fayda degerleri."""
    y_true = np.asarray(y_true)

    if thresholds is None:
        thresholds = np.linspace(0.01, 0.90, 90)

    prevalence = y_true.mean()
    results = []

    for threshold in thresholds:
        if not 0 < threshold < 1:
            raise ValueError("Gecersiz esik degeri.")

        results.append({
            "threshold": float(threshold),
            "model": net_benefit(
                y_true, p, threshold
            ),
            "treat_all": float(
                prevalence
                - (1 - prevalence)
                * threshold / (1 - threshold)
            ),
            "treat_none": 0.0,
        })

    return results
