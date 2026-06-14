from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

import build_graph as bg  # 重用 conn.log → edges_per_window 的解析/聚合

# 越大越異常的數值權重分量（cv_iat 是規律性、不在此列，另行解讀）
WEIGHT_METRICS = ["n_flows", "total_pkts", "total_bytes"]
BENIGN_LABELS = {"Benign", "benign", "-", "UNKNOWN"}


def load_edges_per_window(path: str, window: float, benign_only: bool = False) -> pd.DataFrame:
    """conn.log → 正規化 → 切窗 → 逐邊聚合（可選只留 benign）。"""
    df = bg.normalize(bg.parse_zeek_log(path))
    if benign_only:
        df = df[df["label"].isin(BENIGN_LABELS)].copy()
        if df.empty:
            raise SystemExit(f"{path}: 過濾 benign 後沒有任何 flow。")
    df = bg.assign_windows(df, window)
    n_windows = int(df["window_id"].nunique())
    epw = bg.edges_per_window(df)
    return epw, n_windows


# ----------------------------- 學門檻 ----------------------------- #
def fit_threshold(epw: pd.DataFrame, n_windows: int, alpha: float = 0.5,
                  pct: float = 99.0) -> dict:
    """從正常流量逐邊估 p_e 與權重門檻 τ_e，外加全域 fallback。"""
    model = {"n_windows": n_windows, "alpha": alpha, "pct": pct,
             "edges": {}, "global_thr": {}, "p_e_prior": alpha / (n_windows + 2 * alpha)}

    for metric in WEIGHT_METRICS:
        vals = epw[metric].dropna().to_numpy()
        model["global_thr"][metric] = float(np.percentile(vals, pct)) if len(vals) else 0.0

    for (src, dst), sub in epw.groupby(["src", "dst"]):
        present = sub["window_id"].nunique()
        thr = {}
        for metric in WEIGHT_METRICS:
            vals = sub[metric].dropna().to_numpy()
            # 門檻取 max(該邊 p99, 全域 p99)，避免極少樣本把門檻壓太低造成大量誤報
            edge_p = float(np.percentile(vals, pct)) if len(vals) else 0.0
            thr[metric] = max(edge_p, model["global_thr"][metric])
        model["edges"][f"{src}|{dst}"] = {
            "p_e": (present + alpha) / (n_windows + 2 * alpha),
            "thr": thr,
        }
    return model


# ----------------------------- 偵測 ----------------------------- #
def score_row(row, model: dict) -> tuple[float, int]:
    """回傳 (anomaly_score, pred)。score 連續(給 AUC)，pred 二元(給混淆矩陣)。"""
    key = f"{row['src']}|{row['dst']}"
    edge = model["edges"].get(key)

    if edge is None:
        # 新邊：訓練期沒看過 → p_e 用先驗下界，直接判異常
        exceed = _exceedance(row, model["global_thr"])
        score = 1.0 + (1.0 - model["p_e_prior"]) + exceed   # ≥ 2.0，明顯高於既有邊
        return score, 1

    exceed = _exceedance(row, edge["thr"])
    score = exceed  # 既有邊的異常度 = 權重超門檻幅度
    pred = 1 if exceed > 0 else 0
    return score, pred


def _exceedance(row, thr: dict) -> float:
    """各權重分量超過門檻的相對幅度，取最大值；都沒超過則為 0。"""
    vals = []
    for metric in WEIGHT_METRICS:
        t = thr.get(metric, 0.0)
        v = float(row[metric]) if pd.notna(row[metric]) else 0.0
        if t > 0:
            vals.append(max(0.0, (v - t) / t))
        elif v > 0:
            vals.append(1.0)
    return max(vals) if vals else 0.0


# ----------------------------- 指標 ----------------------------- #
def roc_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Mann-Whitney 排名法計算 ROC-AUC（不依賴 sklearn）。"""
    pos, neg = score[y_true == 1], score[y_true == 0]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.arange(1, len(score) + 1)
    # 處理同分：用平均排名
    s_sorted = score[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            avg = (ranks[order[i]] + ranks[order[j]]) / 2
            for k in range(i, j + 1):
                ranks[order[k]] = avg
        i = j + 1
    sum_pos = ranks[y_true == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pr_auc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Average Precision：依分數由高到低掃描，對 recall 增量加權 precision。"""
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    yt = y_true[order]
    tp = np.cumsum(yt == 1)
    fp = np.cumsum(yt == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    ap, prev_r = 0.0, 0.0
    for p, r in zip(precision, recall):
        ap += p * (r - prev_r)
        prev_r = r
    return float(ap)


def metrics(y_true: np.ndarray, y_pred: np.ndarray, score: np.ndarray) -> dict:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    acc = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "TP": tp, "FP": fp, "TN": tn, "FN": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "accuracy": acc, "fpr": fpr,
        "roc_auc": roc_auc(y_true, score), "pr_auc": pr_auc(y_true, score),
    }


def split_single(path: str, window: float, split_frac: float):
    """單檔模式：一份(IoT-23 已 labeled) conn.log 依時間切成 train/test。
    前 split_frac 比例的時間窗 → 只取 benign 學門檻；其餘 → 全量(含惡意)驗證。"""
    df = bg.assign_windows(bg.normalize(bg.parse_zeek_log(path)), window)
    wids = np.sort(df["window_id"].unique())
    if len(wids) < 2:
        raise SystemExit(
            f"{path}: 只切出 {len(wids)} 個時間窗，無法做時間切分。"
            f" 請把 --window 調小（目前 {window:.0f}s）。")
    cut = wids[int(len(wids) * split_frac)]
    train_df = df[(df["window_id"] < cut) & df["label"].isin(BENIGN_LABELS)].copy()
    test_df = df[df["window_id"] >= cut].copy()
    if train_df.empty:
        raise SystemExit(f"{path}: 前段沒有 benign flow 可學門檻，無法用單檔時間切分。")
    if test_df.empty:
        raise SystemExit(f"{path}: 後段沒有 flow 可驗證，請調整 --split-frac。")
    epw_tr = bg.edges_per_window(train_df)
    n_win_tr = int(train_df["window_id"].nunique())
    epw_te = bg.edges_per_window(test_df)
    return epw_tr, n_win_tr, epw_te


def split_single_by_label(path: str, window: float, benign_holdout: float, seed: int = 42):
    """單檔模式(Mode B)：一份 conn.log 依 label 拆分。
    benign flow → 大部分學門檻 + 建白名單；保留 benign_holdout 比例的 benign 當測試負樣本。
    malicious flow → 全部進測試集當正樣本。
    這樣測試集同時有良性(量 FP/FPR)與惡意(量 Recall)，指標才完整。"""
    df = bg.assign_windows(bg.normalize(bg.parse_zeek_log(path)), window)
    epw = bg.edges_per_window(df)
    is_benign = epw["label"].isin(BENIGN_LABELS)
    benign, mal = epw[is_benign], epw[~is_benign]
    if benign.empty:
        raise SystemExit(f"{path}: 沒有任何 benign flow，無法學門檻。請改用兩檔模式 --train/--test。")
    if mal.empty:
        raise SystemExit(f"{path}: 沒有任何 malicious flow，無從驗證。")

    test_benign = benign.sample(frac=benign_holdout, random_state=seed) if benign_holdout > 0 \
        else benign.iloc[0:0]
    train_benign = benign.drop(test_benign.index)
    if train_benign.empty:
        raise SystemExit(f"{path}: benign_holdout={benign_holdout} 太大，訓練集沒樣本。")

    epw_tr = train_benign
    n_win_tr = int(train_benign["window_id"].nunique())
    epw_te = pd.concat([test_benign, mal], ignore_index=True)
    if test_benign.empty:
        print("  [警告] benign-holdout=0：測試集沒有良性樣本，FP/FPR/specificity/ROC-AUC 不具意義。")
    return epw_tr, n_win_tr, epw_te


def main(argv=None):
    ap = argparse.ArgumentParser(description="正常流量學門檻 → 惡意資料驗證 → performance metrics")
    ap.add_argument("--single", help="單一(IoT-23 已 labeled) conn.log，於程式內拆 train/test")
    ap.add_argument("--split-mode", choices=["label", "temporal"], default="label",
                    help="單檔拆分方式：label=依標籤(Mode B,預設) / temporal=依時間")
    ap.add_argument("--benign-holdout", type=float, default=0.3,
                    help="label 模式下保留多少比例 benign 當測試負樣本，預設 0.3")
    ap.add_argument("--split-frac", type=float, default=0.5,
                    help="temporal 模式下前段(學門檻)占比，預設 0.5")
    ap.add_argument("--train", help="正常流量 conn.log（學門檻）；兩檔模式用")
    ap.add_argument("--test", help="測試 conn.log（含惡意，驗證）；兩檔模式用")
    ap.add_argument("--window", type=float, default=60.0, help="時間窗大小（秒）")
    ap.add_argument("--train-benign-only", action="store_true",
                    help="兩檔模式下只用 label=Benign 的 flow 學門檻（訓練集若含惡意請開）")
    ap.add_argument("--pct", type=float, default=99.0, help="權重門檻百分位，預設 P99")
    ap.add_argument("--out-dir", default="out_eval", help="輸出目錄")
    args = ap.parse_args(argv)

    if not args.single and not (args.train and args.test):
        ap.error("請擇一：單檔模式 --single FILE，或 兩檔模式 --train FILE --test FILE")
    os.makedirs(args.out_dir, exist_ok=True)

    # 1) 取得 train / test 的逐邊權重表
    if args.single:
        if args.split_mode == "label":
            print(f"[單檔模式/Mode B] {args.single}  benign 學門檻(保留 {args.benign_holdout:.0%} 當測試負樣本) + 全部 malicious 驗證")
            epw_tr, n_win_tr, epw_te = split_single_by_label(
                args.single, args.window, args.benign_holdout)
        else:
            print(f"[單檔模式/時間切分] {args.single}  前 {args.split_frac:.0%} 時間窗(benign)學門檻，其餘驗證")
            epw_tr, n_win_tr, epw_te = split_single(args.single, args.window, args.split_frac)
    else:
        epw_tr, n_win_tr = load_edges_per_window(args.train, args.window, args.train_benign_only)
        epw_te, _ = load_edges_per_window(args.test, args.window, benign_only=False)

    # 2) 學門檻
    model = fit_threshold(epw_tr, n_win_tr, pct=args.pct)
    with open(os.path.join(args.out_dir, "threshold_model.json"), "w") as fh:
        json.dump(model, fh, indent=2, ensure_ascii=False)

    # 3) 驗證：逐邊比對門檻
    scores, preds = [], []
    for _, row in epw_te.iterrows():
        s, p = score_row(row, model)
        scores.append(s)
        preds.append(p)
    epw_te = epw_te.copy()
    epw_te["anomaly_score"] = scores
    epw_te["pred"] = preds
    epw_te["y_true"] = (~epw_te["label"].isin(BENIGN_LABELS)).astype(int)
    epw_te["is_new_edge"] = [
        f"{r.src}|{r.dst}" not in model["edges"] for r in epw_te.itertuples()
    ]
    epw_te.to_csv(os.path.join(args.out_dir, "test_scored.csv"), index=False)

    m = metrics(epw_te["y_true"].to_numpy(),
                epw_te["pred"].to_numpy(),
                epw_te["anomaly_score"].to_numpy())

    # 3) 報告
    print("=" * 60)
    print(f"訓練邊數(benign): {len(model['edges'])}   訓練窗數: {n_win_tr}")
    print(f"測試邊-窗紀錄數 : {len(epw_te)}   其中新邊: {int(epw_te['is_new_edge'].sum())}")
    print(f"測試正樣本(惡意): {int(epw_te['y_true'].sum())}   "
          f"負樣本(良性): {int((epw_te['y_true']==0).sum())}")
    print("-" * 60)
    print("混淆矩陣            預測異常   預測正常")
    print(f"  實際惡意           {m['TP']:>6}    {m['FN']:>6}")
    print(f"  實際良性           {m['FP']:>6}    {m['TN']:>6}")
    print("-" * 60)
    print(f"Precision : {m['precision']:.4f}")
    print(f"Recall    : {m['recall']:.4f}")
    print(f"F1        : {m['f1']:.4f}")
    print(f"Accuracy  : {m['accuracy']:.4f}")
    print(f"FPR       : {m['fpr']:.4f}")
    print(f"ROC-AUC   : {m['roc_auc']:.4f}")
    print(f"PR-AUC    : {m['pr_auc']:.4f}")
    print("-" * 60)
    print(f"[輸出] {os.path.join(args.out_dir, 'threshold_model.json')}")
    print(f"[輸出] {os.path.join(args.out_dir, 'test_scored.csv')}")
    print("=" * 60)


if __name__ == "__main__":
    main()
