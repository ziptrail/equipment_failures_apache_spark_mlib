import argparse
import pandas as pd
import os
from config import FIG_DIR, LABEL_COL, ID_COL, TIME_COL

def show_fast(threshold=0.5, n=10):
    path = f"{FIG_DIR}/test_predictions_RandomForestClassifier.csv"
    if not os.path.exists(path):
        raise RuntimeError(f"Файл {path} не найден. Сначала запустите train_rf.py.")
    
    df = pd.read_csv(path)
    
    print(f"Тестовых строк: {len(df)}, доля отказов: {df[LABEL_COL].mean():.3%}")
    
    df["decision"] = (df["prob_1"] >= threshold).astype(int)
    
    print(f"Помечено при пороге {threshold}: {df['decision'].sum()} ({df['decision'].mean():.3%})")
    
    cols = [ID_COL, TIME_COL, LABEL_COL, "prob_1", "decision"]
    
    print("\nНаибольший риск:\n", df.sort_values("prob_1", ascending=False).head(n)[cols].to_string(index=False))
    print("\nНаименьший риск:\n", df.sort_values("prob_1", ascending=True).head(n)[cols].to_string(index=False))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.5, help="Порог вероятности для тревоги")
    ap.add_argument("-n", type=int, default=10, help="Сколько строк показать")
    args = ap.parse_args()
    
    show_fast(threshold=args.threshold, n=args.n)