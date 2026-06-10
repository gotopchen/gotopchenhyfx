"""
好公司因子 (Quality) — 权重 45%
在概念板块内做截面排名，找出真龙头、排除蹭概念的

Q1: ROIC 持续性 — 近4季 ROIC > 8% 的季数占比 (35%)
Q2: 毛利率截面分位 — 概念内毛利率百分位排名 (25%)
Q3: 利润 vs 营收增速差 — 规模效应信号 (25%)
Q4: 经营现金流/营收 — 现金流健康度 (15%)

硬门槛: 毛利率概念内后 20% → 直接排除 (去伪)
"""

import pandas as pd
import numpy as np
from data.cleaner import compute_zscore


def calc_quality_factor(financials: pd.DataFrame,
                        concept_map: pd.DataFrame = None) -> pd.DataFrame:
    """
    计算好公司质量因子（概念内截面排名）

    Args:
        financials: 财报数据 (单期或多期)
           必须含: stock_code, stock_name, roic, gross_margin,
                   net_profit, revenue, ocf, revenue_yoy, net_profit_yoy
           多期需含: report_date
        concept_map: [stock_code, concept_name] 概念映射

    Returns:
        DataFrame [stock_code, stock_name, concept_name,
                   quality_score, roic_persist, gm_pct,
                   profit_vs_rev, ocf_to_rev,
                   is_fake_concept]  ← 标记伪概念股
    """
    if financials.empty:
        return pd.DataFrame()

    # 合并概念
    df = financials.copy()
    if concept_map is not None and not concept_map.empty:
        df = df.merge(concept_map, on="stock_code", how="left")
    if "concept_name" not in df.columns:
        df["concept_name"] = "全市场"

    # 只保留有概念的
    df["concept_name"] = df["concept_name"].fillna("其他")

    stocks = df[["stock_code", "concept_name"]].drop_duplicates()
    if "stock_name" in df.columns:
        name_map = df.groupby("stock_code")["stock_name"].first().reset_index()
        stocks = stocks.merge(name_map, on="stock_code", how="left")
    scores = stocks.copy()

    # ———— Q1: ROIC 持续性 (35%) ————
    if "roic" in df.columns and "report_date" in df.columns:
        df_sorted = df.sort_values(["stock_code", "report_date"])
        # 取最近 4 季
        def _roic_persist(grp):
            recent = grp["roic"].tail(4)
            if len(recent) == 0:
                return 0.0
            return (recent > 0.08).sum() / len(recent)

        persist = df_sorted.groupby("stock_code").apply(_roic_persist).reset_index()
        persist.columns = ["stock_code", "roic_persist"]
        scores = scores.merge(persist, on="stock_code", how="left")
    else:
        # 单期: 只看当前 ROIC
        if "roic" in df.columns:
            latest = df.groupby("stock_code")["roic"].last().reset_index()
            latest["roic_persist"] = (latest["roic"].fillna(0) > 0.08).astype(float)
            scores = scores.merge(latest[["stock_code", "roic_persist"]], on="stock_code", how="left")
        else:
            scores["roic_persist"] = 0.5

    scores["roic_persist"] = scores["roic_persist"].fillna(0)

    # ———— Q2: 毛利率截面分位 (25%) ————
    if "gross_margin" in df.columns:
        # 取最新一期毛利率
        if "report_date" in df.columns:
            gm = df.sort_values("report_date").groupby("stock_code").last().reset_index()
        else:
            gm = df.copy()
        gm = gm[["stock_code", "gross_margin", "concept_name"]].dropna(subset=["gross_margin"])

        # 概念内排名
        gm["gm_pct"] = gm.groupby("concept_name")["gross_margin"].transform(
            lambda x: x.rank(pct=True)
        )
        scores = scores.merge(gm[["stock_code", "gm_pct"]], on="stock_code", how="left")
    else:
        scores["gm_pct"] = 0.5

    scores["gm_pct"] = scores["gm_pct"].fillna(0.5)

    # —— 硬门槛: 毛利率后 20% → 标记为伪概念股 ——
    scores["is_fake_concept"] = scores["gm_pct"] < 0.20

    # ———— Q3: 利润增速 vs 营收增速 (25%) ————
    if "net_profit_yoy" in df.columns and "revenue_yoy" in df.columns:
        if "report_date" in df.columns:
            latest = df.sort_values("report_date").groupby("stock_code").last().reset_index()
        else:
            latest = df.copy()

        latest["profit_minus_rev"] = (
            latest["net_profit_yoy"].fillna(0) - latest["revenue_yoy"].fillna(0)
        )
        # 利润增速超过营收增速 → 规模效应释放
        # 在概念内做截面排名
        if "concept_name" in latest.columns:
            latest["profit_vs_rev"] = latest.groupby("concept_name")["profit_minus_rev"].transform(
                lambda x: x.rank(pct=True)
            )
        else:
            latest["profit_vs_rev"] = latest["profit_minus_rev"].rank(pct=True)

        scores = scores.merge(latest[["stock_code", "profit_vs_rev"]],
                            on="stock_code", how="left")
    else:
        scores["profit_vs_rev"] = 0.5

    scores["profit_vs_rev"] = scores["profit_vs_rev"].fillna(0.5)

    # ———— Q4: 经营现金流/营收 (15%) ————
    if "ocf" in df.columns and "revenue" in df.columns:
        if "report_date" in df.columns:
            latest = df.sort_values("report_date").groupby("stock_code").last().reset_index()
        else:
            latest = df.copy()

        latest["ocf_to_rev"] = np.where(
            (latest["revenue"].fillna(0).abs() > 1e6),
            latest["ocf"].fillna(0) / latest["revenue"].abs(),
            0
        )
        latest["ocf_to_rev"] = latest["ocf_to_rev"].clip(-0.5, 0.5)

        # 概念内排名
        if "concept_name" in latest.columns:
            latest["ocf_to_rev_pct"] = latest.groupby("concept_name")["ocf_to_rev"].transform(
                lambda x: x.rank(pct=True)
            )
        else:
            latest["ocf_to_rev_pct"] = latest["ocf_to_rev"].rank(pct=True)

        scores = scores.merge(latest[["stock_code", "ocf_to_rev_pct"]],
                            on="stock_code", how="left")
        scores = scores.rename(columns={"ocf_to_rev_pct": "ocf_to_rev"})
    else:
        scores["ocf_to_rev"] = 0.5

    scores["ocf_to_rev"] = scores["ocf_to_rev"].fillna(0.5)

    # ———— 合成 ————
    weights = {
        "roic_persist": 0.35,
        "gm_pct": 0.25,
        "profit_vs_rev": 0.25,
        "ocf_to_rev": 0.15,
    }

    scores["quality_raw"] = sum(
        compute_zscore(scores[c].fillna(0.5)) * w
        for c, w in weights.items()
        if c in scores.columns
    )
    scores["quality_score"] = compute_zscore(scores["quality_raw"])

    cols_out = ["stock_code", "quality_score",
                "roic_persist", "gm_pct", "profit_vs_rev", "ocf_to_rev",
                "is_fake_concept"]
    if "stock_name" in scores.columns:
        cols_out.insert(1, "stock_name")
    if "concept_name" in scores.columns:
        cols_out.insert(2, "concept_name")

    return scores[[c for c in cols_out if c in scores.columns]]
