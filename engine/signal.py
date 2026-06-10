"""
信号生成与预警规则
识别多维度共振的行业
"""

import pandas as pd
import numpy as np
from engine.scorer import get_latest_scores


def generate_signals() -> list[dict]:
    """
    基于最新综合评分生成预警信号
    返回: [{industry_name, signal_type, reason, urgency}, ...]
    """
    scores = get_latest_scores()
    if scores.empty:
        return []

    signals = []

    # 信号1: 综合评分排名前5
    top5 = scores.nlargest(5, "total_score")
    for _, row in top5.iterrows():
        signals.append({
            "industry": row["industry_name"],
            "type": "综合排名TOP5",
            "detail": f"综合评分 {row['total_score']:.3f}",
            "urgency": "high",
        })

    # 信号2: 多因子共振 (资金面 + 动量同时在前10)
    top10 = scores.nlargest(10, "total_score")
    for _, row in top10.iterrows():
        if (row.get("fund_flow_score", 0) > 0.5 and
                row.get("momentum_score", 0) > 0.5):
            signals.append({
                "industry": row["industry_name"],
                "type": "资金+动量共振",
                "detail": f"资金面 {row['fund_flow_score']:.2f}, 动量 {row['momentum_score']:.2f}",
                "urgency": "high",
            })

    # 信号3: 估值低位 + 资金开始流入
    for _, row in scores.iterrows():
        if (row.get("valuation_score", 0) > 0.7 and
                row.get("fund_flow_score", 0) > 0):
            signals.append({
                "industry": row["industry_name"],
                "type": "估值洼地+资金介入",
                "detail": f"估值评分 {row['valuation_score']:.2f}",
                "urgency": "medium",
            })

    # 信号4: 排名跃升（较上月提升5名以上，需有历史数据）
    try:
        from engine.scorer import get_score_history
        hist = get_score_history()
        if not hist.empty:
            hist["eval_date"] = pd.to_datetime(hist["eval_date"])
            dates = sorted(hist["eval_date"].unique())
            if len(dates) >= 2:
                latest = hist[hist["eval_date"] == dates[-1]]
                prev = hist[hist["eval_date"] == dates[-2]]
                merged = latest.merge(
                    prev[["industry_name", "rank"]],
                    on="industry_name", suffixes=("", "_prev"), how="left"
                )
                merged["rank_change"] = (merged["rank_prev"].fillna(32) -
                                         merged["rank"])
                jumpers = merged[merged["rank_change"] >= 5]
                for _, row in jumpers.iterrows():
                    signals.append({
                        "industry": row["industry_name"],
                        "type": "排名跃升",
                        "detail": f"从第{int(row['rank_prev'])}升至第{int(row['rank'])}名",
                        "urgency": "medium",
                    })
    except Exception:
        pass

    return signals


def print_signals():
    """打印当前预警信号"""
    signals = generate_signals()
    if not signals:
        print("当前无预警信号。")
        return

    print("\n" + "=" * 60)
    print("行业资金流向预警信号")
    print("=" * 60)

    for sig in sorted(signals, key=lambda x: {"high": 0, "medium": 1, "low": 2}[x["urgency"]]):
        icon = "🔴" if sig["urgency"] == "high" else "🟡" if sig["urgency"] == "medium" else "🟢"
        print(f"  {icon} [{sig['type']}] {sig['industry']} — {sig['detail']}")


# —————————————————————————— 概念板块信号 ——————————————————————————

def generate_concept_signals() -> list[dict]:
    """基于最新概念综合评分生成预警信号"""
    from engine.concept_scorer import get_latest_concept_scores
    scores = get_latest_concept_scores()
    if scores.empty:
        return []

    signals = []

    # 信号1: 综合评分排名前5
    top5 = scores.nlargest(5, "total_score")
    for _, row in top5.iterrows():
        signals.append({
            "concept": row["concept_name"],
            "type": "综合排名TOP5",
            "detail": f"综合评分 {row['total_score']:.3f}",
            "urgency": "high",
        })

    # 信号2: 多因子共振 (动量 + 资金面同时在前10)
    top10 = scores.nlargest(10, "total_score")
    for _, row in top10.iterrows():
        if (row.get("fund_flow_score", 0) > 0.5 and
                row.get("momentum_score", 0) > 0.5):
            signals.append({
                "concept": row["concept_name"],
                "type": "资金+动量共振",
                "detail": f"资金面 {row['fund_flow_score']:.2f}, 动量 {row['momentum_score']:.2f}",
                "urgency": "high",
            })

    # 信号3: 排名跃升
    try:
        from db.engine import get_session
        from db.models import CompositeConceptScores
        session = get_session()
        query = session.query(CompositeConceptScores).order_by(CompositeConceptScores.eval_date)
        hist = pd.read_sql(query.statement, session.bind)
        session.close()

        if not hist.empty:
            hist["eval_date"] = pd.to_datetime(hist["eval_date"])
            dates = sorted(hist["eval_date"].unique())
            if len(dates) >= 2:
                latest = hist[hist["eval_date"] == dates[-1]]
                prev = hist[hist["eval_date"] == dates[-2]]
                merged = latest.merge(
                    prev[["concept_name", "rank"]],
                    on="concept_name", suffixes=("", "_prev"), how="left"
                )
                merged["rank_change"] = (merged["rank_prev"].fillna(
                    len(merged) + 1) - merged["rank"])
                jumpers = merged[merged["rank_change"] >= 5]
                for _, row in jumpers.iterrows():
                    signals.append({
                        "concept": row["concept_name"],
                        "type": "排名跃升",
                        "detail": f"从第{int(row['rank_prev'])}升至第{int(row['rank'])}名",
                        "urgency": "medium",
                    })
    except Exception:
        pass

    return signals
