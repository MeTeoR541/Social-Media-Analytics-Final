from __future__ import annotations

import argparse
import os
import sys
from typing import Optional

import numpy as np
import pandas as pd
import networkx as nx


# Zeek 缺值符號
ZEEK_UNSET = {"-", "(empty)"}
# 核心欄位（不一定全部存在，缺的會以 0 / NaN 補）
NUMERIC_FIELDS = [
    "duration", "orig_bytes", "resp_bytes", "orig_pkts", "resp_pkts",
    "orig_ip_bytes", "resp_ip_bytes",
]


def parse_zeek_log(path: str) -> pd.DataFrame:
    """解析 Zeek conn.log（依 #fields 表頭，相容 IoT-23 labeled）。"""
    sep = "\t"
    fields: Optional[list[str]] = None
    rows: list[list[str]] = []

    with open(path, "r", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith("#"):
                if line.startswith("#separator"):
                    # 形如 "#separator \x09"
                    token = line.split(" ", 1)[1].strip()
                    sep = token.encode().decode("unicode_escape")
                elif line.startswith("#fields"):
                    fields = line.split("\t")[1:]
                continue
            # 資料列
            parts = line.split(sep)
            rows.append(parts)

    if fields is None:
        raise ValueError(
            f"{path}: 找不到 #fields 表頭，無法判斷欄位。"
            " 請確認是 Zeek conn.log 格式。"
        )

    # IoT-23 quirk：label/detailed-label 有時以空白而非 sep 接在最後一欄。
    # 若資料列欄數 < fields 數，嘗試把最後一個 token 以空白再切開補齊。
    fixed_rows = []
    n_expected = len(fields)
    for parts in rows:
        if len(parts) < n_expected and parts:
            tail = parts[-1].split()
            if len(parts) - 1 + len(tail) == n_expected:
                parts = parts[:-1] + tail
        # 截斷 / 補齊到固定欄數，避免 DataFrame 報錯
        if len(parts) > n_expected:
            parts = parts[:n_expected]
        elif len(parts) < n_expected:
            parts = parts + ["-"] * (n_expected - len(parts))
        fixed_rows.append(parts)

    df = pd.DataFrame(fixed_rows, columns=fields)
    return df


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """欄位正規化：型別轉換、缺值處理、補上 label 欄。"""
    required = {"ts", "id.orig_h", "id.resp_h"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"conn.log 缺少必要欄位：{missing}")

    # 缺值 → NaN
    df = df.replace(list(ZEEK_UNSET), np.nan)

    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    df = df.dropna(subset=["ts", "id.orig_h", "id.resp_h"]).copy()

    for col in NUMERIC_FIELDS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    for col in ["proto", "service"]:
        df[col] = df[col].fillna("-") if col in df.columns else "-"

    # 標籤（IoT-23）。沒有就標 UNKNOWN，方便自建流量沿用同一套 schema。
    if "label" in df.columns:
        df["label"] = df["label"].fillna("-")
    elif "detailed-label" in df.columns:
        df["label"] = df["detailed-label"].fillna("-")
    else:
        df["label"] = "UNKNOWN"

    df["total_pkts"] = df["orig_pkts"] + df["resp_pkts"]
    df["total_bytes"] = df["orig_bytes"] + df["resp_bytes"]
    return df


def assign_windows(df: pd.DataFrame, window: float) -> pd.DataFrame:
    """依時間窗大小 window(秒) 指派 window_id（以全域最小 ts 為起點）。"""
    t0 = df["ts"].min()
    df = df.copy()
    df["window_id"] = ((df["ts"] - t0) // window).astype(int)
    df["window_start"] = t0 + df["window_id"] * window
    return df


def _cv_iat(timestamps: np.ndarray) -> float:
    """到達間隔的變異係數 CV=σ/μ，衡量週期規律性。需 >=3 筆 flow 才有意義。"""
    if len(timestamps) < 3:
        return np.nan
    iat = np.diff(np.sort(timestamps))
    mu = iat.mean()
    if mu <= 0:
        return np.nan
    return float(iat.std(ddof=0) / mu)


def edges_per_window(df: pd.DataFrame) -> pd.DataFrame:
    """聚合每個 (window, src, dst) 的權重分量。"""
    g = df.groupby(["window_id", "window_start", "id.orig_h", "id.resp_h"])
    agg = g.agg(
        n_flows=("ts", "size"),
        orig_pkts=("orig_pkts", "sum"),
        resp_pkts=("resp_pkts", "sum"),
        total_pkts=("total_pkts", "sum"),
        total_bytes=("total_bytes", "sum"),
        proto=("proto", lambda s: s.mode().iat[0] if not s.mode().empty else "-"),
        service=("service", lambda s: s.mode().iat[0] if not s.mode().empty else "-"),
        label=("label", lambda s: _pick_label(s)),
    )
    # 週期規律性需要原始 ts，另算
    cv = g["ts"].apply(lambda s: _cv_iat(s.to_numpy())).rename("cv_iat")
    out = agg.join(cv).reset_index()
    out = out.rename(columns={"id.orig_h": "src", "id.resp_h": "dst"})
    return out


def _pick_label(s: pd.Series) -> str:
    """一條邊在一個窗內若混有惡意 flow，標籤以「非良性優先」呈現。"""
    vals = set(str(x) for x in s.dropna().unique())
    benignish = {"Benign", "benign", "-", "UNKNOWN"}
    mal = [v for v in vals if v not in benignish]
    if mal:
        return sorted(mal)[0]
    return next(iter(vals)) if vals else "-"


def edge_summary(epw: pd.DataFrame, n_windows_total: int) -> pd.DataFrame:
    """逐邊跨窗統計：連線機率 p_e、各權重分量的 mean/std/p50/p99 與門檻 τ_e。"""
    metrics = ["n_flows", "total_pkts", "total_bytes", "cv_iat"]
    g = epw.groupby(["src", "dst"])

    recs = []
    for (src, dst), sub in g:
        n_present = sub["window_id"].nunique()
        rec = {
            "src": src,
            "dst": dst,
            "proto": sub["proto"].mode().iat[0] if not sub["proto"].mode().empty else "-",
            "service": sub["service"].mode().iat[0] if not sub["service"].mode().empty else "-",
            "label": _pick_label(sub["label"]),
            "n_windows_present": n_present,
            "n_windows_total": n_windows_total,
            "p_e": n_present / n_windows_total if n_windows_total else np.nan,
        }
        for m in metrics:
            vals = sub[m].dropna().to_numpy()
            if len(vals) == 0:
                rec[f"{m}_mean"] = np.nan
                rec[f"{m}_std"] = np.nan
                rec[f"{m}_p50"] = np.nan
                rec[f"{m}_p99"] = np.nan
                if m != "cv_iat":
                    rec[f"{m}_thr_p99"] = np.nan
                    rec[f"{m}_thr_3sigma"] = np.nan
                continue
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=0))
            rec[f"{m}_mean"] = mean
            rec[f"{m}_std"] = std
            rec[f"{m}_p50"] = float(np.percentile(vals, 50))
            rec[f"{m}_p99"] = float(np.percentile(vals, 99))
            # 門檻只對「越大越異常」的數值分量計算（cv_iat 是規律性，另行解讀）
            if m != "cv_iat":
                rec[f"{m}_thr_p99"] = float(np.percentile(vals, 99))
                rec[f"{m}_thr_3sigma"] = mean + 3 * std
        recs.append(rec)

    return pd.DataFrame(recs).sort_values(["p_e", "n_flows_mean"], ascending=False)


def build_aggregate_graph(es: pd.DataFrame) -> nx.DiGraph:
    """以 edge_summary 建整段流量的加權有向圖。"""
    G = nx.DiGraph()
    for _, r in es.iterrows():
        G.add_edge(
            r["src"], r["dst"],
            weight=float(r["n_flows_mean"]) if pd.notna(r["n_flows_mean"]) else 0.0,
            p_e=float(r["p_e"]) if pd.notna(r["p_e"]) else 0.0,
            total_bytes_mean=float(r["total_bytes_mean"]) if pd.notna(r["total_bytes_mean"]) else 0.0,
            cv_iat_mean=float(r["cv_iat_mean"]) if pd.notna(r["cv_iat_mean"]) else -1.0,
            proto=str(r["proto"]),
            service=str(r["service"]),
            label=str(r["label"]),
        )
    return G


def main(argv=None):
    ap = argparse.ArgumentParser(description="Zeek conn.log → 加權社群圖 + 逐邊權重/門檻")
    ap.add_argument("--input", nargs="+", required=True, help="一個或多個 Zeek conn.log")
    ap.add_argument("--window", type=float, default=60.0, help="時間窗大小（秒），預設 60")
    ap.add_argument("--out-dir", default="out", help="輸出目錄，預設 out/")
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)

    frames = []
    for path in args.input:
        raw = parse_zeek_log(path)
        frames.append(normalize(raw))
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        sys.exit("沒有可用的 flow 記錄（解析後為空）。")

    df = assign_windows(df, args.window)
    n_windows_total = int(df["window_id"].nunique())

    epw = edges_per_window(df)
    es = edge_summary(epw, n_windows_total)
    G = build_aggregate_graph(es)

    epw_path = os.path.join(args.out_dir, "edges_per_window.csv")
    es_path = os.path.join(args.out_dir, "edge_summary.csv")
    g_path = os.path.join(args.out_dir, "graph.graphml")
    epw.to_csv(epw_path, index=False)
    es.to_csv(es_path, index=False)
    nx.write_graphml(G, g_path)

    # 摘要
    span = df["ts"].max() - df["ts"].min()
    print("=" * 60)
    print(f"輸入檔案     : {', '.join(args.input)}")
    print(f"flow 總數    : {len(df):,}")
    print(f"時間跨度     : {span:.1f} 秒")
    print(f"時間窗大小   : {args.window:.0f} 秒  →  共 {n_windows_total} 個窗")
    print(f"節點數       : {G.number_of_nodes()}")
    print(f"邊數         : {G.number_of_edges()}")
    print(f"標籤分佈     : {df['label'].value_counts().to_dict()}")
    print("-" * 60)
    print(f"[輸出] {epw_path}")
    print(f"[輸出] {es_path}")
    print(f"[輸出] {g_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
