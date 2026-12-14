import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import FIG_DIR

os.makedirs(FIG_DIR, exist_ok=True)

def plot_confusion(model="RandomForestClassifier"):
    df = pd.read_csv(f"{FIG_DIR}/metrics_{model}.csv").iloc[0]
    cm = [[df["tn"], df["fp"]], [df["fn"], df["tp"]]]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["прогноз 0", "прогноз 1"]); ax.set_yticklabels(["факт 0", "факт 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center")
    ax.set_title(f"Матрица ошибок ({model})")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/confusion_matrix_{model}.png", dpi=150); plt.close(fig)

def plot_thresholds(model="RandomForestClassifier"):
    df = pd.read_csv(f"{FIG_DIR}/thresholds_{model}.csv")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(df["threshold"], df["precision"], marker="o", label="precision")
    ax.plot(df["threshold"], df["recall"], marker="s", label="recall")
    ax.plot(df["threshold"], df["f1"], marker="^", label="F1")
    ax.set_xlabel("threshold"); ax.set_ylabel("metric")
    ax.grid(True, alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/thresholds_{model}.png", dpi=150); plt.close(fig)

def plot_feature_importance(top_n=15):
    df = pd.read_csv(f"{FIG_DIR}/feature_importance.csv").head(top_n)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(df["feature"][::-1], df["importance"][::-1])
    ax.set_xlabel("importance"); ax.set_title(f"Топ-{top_n} фич (RandomForest)")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/feature_importance.png", dpi=150); plt.close(fig)

def plot_lr_coefficients(top_n=15):
    df = pd.read_csv(f"{FIG_DIR}/lr_coefficients.csv").head(top_n)
    colors = ["#d62728" if c > 0 else "#1f77b4" for c in df["coef"]]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(df["feature"][::-1], df["coef"][::-1], color=colors[::-1])
    ax.set_xlabel("coefficient"); ax.set_title(f"Топ-{top_n} коэффициентов (LogisticRegression)")
    fig.tight_layout(); fig.savefig(f"{FIG_DIR}/lr_coefficients.png", dpi=150); plt.close(fig)

if __name__ == "__main__":
    plot_confusion(); plot_thresholds(); plot_feature_importance(); plot_lr_coefficients()
    print(f"Графики сохранены в {FIG_DIR}/")
