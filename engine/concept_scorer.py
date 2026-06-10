"""
概念板块综合评分引擎 (重构版)

核心理念: 资金流入预判 + 动量确认，而非单纯追涨

资金流因子 (40%):  4子因子 — 20日窗口量价背离为核心信号
  流入强度 (30%):  20日成交额 / 60日均成交额 — 钱在进来吗
  流入加速 (25%):  近10日 vs 前10日成交额变化 — 进来在加速吗
  量价背离 (25%):  20日成交额分位 − 20日涨幅分位 ⭐ 核心
  长钱确认 (20%):  北向资金60日趋势 vs 20日趋势一致性

动量因子 (40%):  4/12周收益 + 趋势结构
情绪因子 (20%):  量价背离的补充信号
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from db.engine import get_session
from db.models import ConceptIndexDaily, CompositeConceptScores, NorthFlowDaily
from data.cleaner import compute_zscore


def run_concept_scoring(eval_date: str = None):
    """计算概念板块综合评分并写入数据库"""
    if eval_date is None:
        eval_date = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    eval_dt = pd.to_datetime(eval_date)

    session = get_session()

    # 概念板块指数日线
    query = session.query(ConceptIndexDaily)
    df = pd.read_sql(query.statement, session.bind)

    # 北向资金 (全市场)
    nf_query = session.query(NorthFlowDaily).order_by(NorthFlowDaily.trade_date)
    north_df = pd.read_sql(nf_query.statement, session.bind)

    session.close()

    if df.empty:
        print("无概念板块数据")
        return pd.DataFrame()

    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values(["concept_name", "trade_date"])

    latest_date = df["trade_date"].max()
    concepts = df["concept_name"].unique()
    print(f"概念评分: {len(concepts)} 个概念, 数据截止 {latest_date.date()}")

    scores = pd.DataFrame({"concept_name": list(concepts)})

    # ============================================================
    # 1. 资金流因子 (40%) — 四子因子
    # ============================================================
    print("[1/3] 资金流因子 (4子因子)...")

    # 各概念截面排名辅助
    def _cross_sectional_pct(series):
        """截面百分位排名 (0~1)"""
        return series.rank(pct=True)

    fund_data = []
    for name in concepts:
        grp = df[df["concept_name"] == name].sort_values("trade_date")
        if len(grp) < 20:
            fund_data.append({"concept_name": name})
            continue

        close = grp["close"]
        amount = grp["amount"] if "amount" in grp.columns else pd.Series(dtype=float)

        if amount.empty or amount.sum() == 0:
            fund_data.append({"concept_name": name})
            continue

        # —— F1: 流入强度 (20日/60日均成交额 − 1) ——
        amt_20d_avg = amount.tail(20).mean()
        amt_60d_avg = amount.tail(min(60, len(amount))).mean()
        inflow_strength = (amt_20d_avg / amt_60d_avg - 1) if amt_60d_avg > 0 else 0

        # —— F2: 流入加速度 (近10日 vs 前10日) ——
        amt_recent_10 = amount.tail(10).mean()
        amt_prev_10 = amount.iloc[-20:-10].mean() if len(amount) >= 20 else amount.head(10).mean()
        inflow_accel = ((amt_recent_10 - amt_prev_10) / amt_prev_10) if amt_prev_10 > 0 else 0

        # —— F3: 量价背离 ⭐ 核心 ——
        # 20日成交额分位 vs 20日涨幅分位
        # 成交额分位高 + 涨幅分位低 → 钱进来了但价没涨 → 蓄力中
        ret_20d = (close.iloc[-1] / close.iloc[-min(20, len(close))] - 1) if len(close) >= 20 else 0
        # 量: 用成交额 / 流通市值代理(这里简化为成交额/收盘价)
        vol_20d = amount.tail(20).mean() / close.tail(20).mean() if close.tail(20).mean() > 0 else 0

        fund_data.append({
            "concept_name": name,
            "inflow_strength": inflow_strength,
            "inflow_accel": inflow_accel,
            "ret_20d": ret_20d,
            "vol_20d": vol_20d,
        })

    fund_df = pd.DataFrame(fund_data)

    # 截面排名
    if "inflow_strength" in fund_df.columns:
        fund_df["inflow_strength_pct"] = _cross_sectional_pct(fund_df["inflow_strength"].fillna(0))
    else:
        fund_df["inflow_strength_pct"] = 0.5

    if "inflow_accel" in fund_df.columns:
        fund_df["inflow_accel_pct"] = _cross_sectional_pct(fund_df["inflow_accel"].fillna(0))
    else:
        fund_df["inflow_accel_pct"] = 0.5

    # F3: 量价背离 = 成交额分位 − 涨幅分位
    if "vol_20d" in fund_df.columns and "ret_20d" in fund_df.columns:
        fund_df["vol_pct"] = _cross_sectional_pct(fund_df["vol_20d"].fillna(0))
        fund_df["ret_pct"] = _cross_sectional_pct(fund_df["ret_20d"].fillna(0))
        fund_df["vol_price_divergence"] = fund_df["vol_pct"] - fund_df["ret_pct"]
        # 正 → 成交额排名 > 涨幅排名 → 钱比价先动 → 蓄力中 ⭐
    else:
        fund_df["vol_price_divergence"] = 0

    # F4: 长钱确认 (北向资金趋势一致性)
    if not north_df.empty:
        north_df = north_df.copy()
        north_df["trade_date"] = pd.to_datetime(north_df["trade_date"])
        north_df = north_df.sort_values("trade_date")
        if "net_inflow" in north_df.columns:
            # 60日净流入趋势 (累计)
            north_60d = north_df["net_inflow"].tail(60).sum()
            north_20d = north_df["net_inflow"].tail(20).sum()
            # 趋势一致性: 60日向上 且 20日也向上 → 最强
            long_trend = 1 if north_60d > 0 else (-1 if north_60d < 0 else 0)
            short_trend = 1 if north_20d > 0 else (-1 if north_20d < 0 else 0)
            # 一致向上=+1, 一致向下=-1, 背离=0
            if long_trend > 0 and short_trend > 0:
                north_confirmation = 1.0
            elif long_trend < 0 and short_trend < 0:
                north_confirmation = -1.0
            else:
                north_confirmation = 0.0
        else:
            north_confirmation = 0.0
    else:
        north_confirmation = 0.0

    # 合成资金流因子
    fund_df["north_confirmation"] = north_confirmation

    fund_df["fund_flow_raw"] = (
        compute_zscore(fund_df["inflow_strength_pct"]) * 0.30 +
        compute_zscore(fund_df["inflow_accel_pct"]) * 0.25 +
        compute_zscore(fund_df["vol_price_divergence"].fillna(0)) * 0.25 +
        fund_df["north_confirmation"] * 0.20
    )
    fund_df["fund_flow_score"] = compute_zscore(fund_df["fund_flow_raw"])

    scores = scores.merge(
        fund_df[["concept_name", "fund_flow_score",
                 "inflow_strength", "inflow_accel",
                 "vol_price_divergence", "north_confirmation"]],
        on="concept_name", how="left"
    )

    # 统计量价背离信号
    n_divergence = (fund_df["vol_price_divergence"] > 0.1).sum() if "vol_price_divergence" in fund_df.columns else 0
    print(f"  量价背离正信号(蓄力中): {n_divergence}/{len(concepts)} 个概念")

    # ============================================================
    # 2. 动量因子 (40%)
    # ============================================================
    print("[2/3] 动量因子...")

    momentum_scores = []
    for name in concepts:
        grp = df[df["concept_name"] == name].sort_values("trade_date")
        if "close" not in grp.columns or len(grp) < 5:
            momentum_scores.append({"concept_name": name})
            continue

        close = grp["close"]
        ret_4w = close.iloc[-1] / close.iloc[-min(20, len(close))] - 1
        ret_12w = close.iloc[-1] / close.iloc[-min(60, len(close))] - 1
        # MA 排列
        ma5 = close.iloc[-5:].mean() if len(close) >= 5 else close.mean()
        ma20 = close.iloc[-min(20, len(close)):].mean()
        trend = (ma5 / ma20 - 1) if ma20 > 0 else 0

        momentum_scores.append({
            "concept_name": name,
            "ret_4w": ret_4w,
            "ret_12w": ret_12w,
            "trend": trend,
        })

    mom_df = pd.DataFrame(momentum_scores)
    for c in ["ret_4w", "ret_12w", "trend"]:
        if c in mom_df.columns:
            mom_df[c] = mom_df[c].fillna(0)

    mom_df["momentum_raw"] = (
        compute_zscore(mom_df["ret_4w"].fillna(0)) * 0.30 +
        compute_zscore(mom_df["ret_12w"].fillna(0)) * 0.45 +
        compute_zscore(mom_df["trend"].fillna(0)) * 0.25
    )
    mom_df["momentum_score"] = compute_zscore(mom_df["momentum_raw"])
    scores = scores.merge(mom_df[["concept_name", "momentum_score"]],
                          on="concept_name", how="left")

    # ============================================================
    # 3. 情绪因子 (20%)
    # ============================================================
    # 补充: 量价背离强 + 资金流入加速 → 情绪还在升温初期
    if "vol_price_divergence" in scores.columns and "inflow_accel" in scores.columns:
        scores["sentiment_raw"] = (
            compute_zscore(scores["vol_price_divergence"].fillna(0)) * 0.6 +
            compute_zscore(scores["inflow_accel"].fillna(0)) * 0.4
        )
        scores["sentiment_score"] = compute_zscore(scores["sentiment_raw"])
    else:
        scores["sentiment_score"] = scores["momentum_score"].fillna(0) * 0.5

    # ============================================================
    # 综合评分
    # ============================================================
    print("[3/3] 综合评分...")

    for c in ["fund_flow_score", "momentum_score", "sentiment_score"]:
        scores[c] = scores[c].fillna(0)

    # 资金流 40% | 动量 40% | 情绪 20%
    scores["total_score"] = (
        scores["fund_flow_score"] * 0.40 +
        scores["momentum_score"] * 0.40 +
        scores["sentiment_score"] * 0.20
    )
    scores["total_score"] = compute_zscore(scores["total_score"])
    scores = scores.sort_values("total_score", ascending=False).reset_index(drop=True)
    scores["rank"] = range(1, len(scores) + 1)

    # Top 5 打印
    print(f"\n  Top 5 概念:")
    for _, row in scores.head(5).iterrows():
        fflow = row.get("fund_flow_score", 0)
        mom = row.get("momentum_score", 0)
        div = row.get("vol_price_divergence", 0)
        print(f"  #{int(row['rank'])} {row['concept_name']:12s} "
              f"资金:{fflow:+.2f} 动量:{mom:+.2f} 背离:{div:+.2f}")

    # 写入数据库
    session = get_session()
    session.query(CompositeConceptScores).filter(
        CompositeConceptScores.eval_date == eval_dt
    ).delete()
    for _, row in scores.iterrows():
        session.add(CompositeConceptScores(
            eval_date=eval_dt,
            concept_name=row["concept_name"],
            concept_code="",
            total_score=row.get("total_score", 0),
            rank=row.get("rank", 0),
            momentum_score=row.get("momentum_score", 0),
            fund_flow_score=row.get("fund_flow_score", 0),
            sentiment_score=row.get("sentiment_score", 0),
            inflow_strength=row.get("inflow_strength", 0),
            inflow_accel=row.get("inflow_accel", 0),
            vol_price_divergence=row.get("vol_price_divergence", 0),
            north_confirmation=row.get("north_confirmation", 0),
        ))
    session.commit()
    session.close()

    return scores


def get_latest_concept_scores() -> pd.DataFrame:
    """获取最新一期概念板块综合评分"""
    session = get_session()
    query = session.query(CompositeConceptScores).order_by(
        CompositeConceptScores.eval_date.desc()
    ).limit(500)
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    if df.empty:
        return pd.DataFrame()
    latest_date = df["eval_date"].max()
    return df[df["eval_date"] == latest_date].sort_values("rank")
