"""
个股三因子综合评分引擎 (重构版)

核心理念: 概念内截面排名 → 同一赛道比优劣

三层逻辑:
  第一层 去伪: 毛利率概念内后20% → 排除; 回撤 > 15% → 排除
  第二层 打分: 好公司(Q)45% + 好价格(V)35% + 好时机(T)20%
  第三层 精选: 每个概念板块内取 Top N

权重:
  Quality 45%: ROIC持续性 + 毛利率分位 + 利润vs营收 + OCF/营收
  Value   35%: 优质溢价率 + 预期差 + PEG分位
  Timing  20%: 60日超额收益 + 资金认可度
"""

import pandas as pd
import numpy as np
from datetime import datetime
from db.engine import get_session
from db.models import StockScores, ConceptIndexDaily
from data.cleaner import compute_zscore
from config import STOCK_TOP_N


def run_stock_scoring(top_concepts: list = None,
                      eval_date: str = None,
                      financials_df: pd.DataFrame = None,
                      stock_daily_df: pd.DataFrame = None,
                      concept_map_df: pd.DataFrame = None,
                      concept_index_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    执行个股三因子综合评分

    Args:
        top_concepts: Top N 热门概念列表
        eval_date: 评估日期
        financials_df: 财报数据 (多期最优)
        stock_daily_df: 个股日线
        concept_map_df: 概念→个股映射 [stock_code, concept_name]
        concept_index_df: 概念板块指数日线 [concept_name, trade_date, close]
    """
    if eval_date is None:
        eval_date = datetime.now().strftime("%Y-%m-%d")
    eval_dt = pd.to_datetime(eval_date)

    print(f"\n{'='*55}")
    print(f"  个股三因子评分 (重构版) — {eval_date}")
    print(f"{'='*55}")

    # ———— 加载数据 ————
    if financials_df is None:
        financials_df = _load_financials_from_db()
    if financials_df.empty:
        print("无财报数据")
        return pd.DataFrame()

    if concept_index_df is None:
        concept_index_df = _load_concept_index_from_db()

    # 概念映射
    if concept_map_df is None:
        from data.stock_fetcher import match_concepts_to_stocks
        concept_map_df = match_concepts_to_stocks(financials_df)

    # 确定选股池
    if top_concepts and concept_map_df is not None and not concept_map_df.empty:
        pool = concept_map_df[concept_map_df["concept_name"].isin(top_concepts)]
        pool_codes = pool["stock_code"].unique()
        print(f"选股池: Top {len(top_concepts)} 概念 × {len(pool_codes)} 只候选股")
    else:
        pool_codes = financials_df["stock_code"].unique()
        concept_map_df = pd.DataFrame({"stock_code": list(pool_codes), "concept_name": "全市场"})
        print(f"选股池: 全市场 {len(pool_codes)} 只")

    if len(pool_codes) < 3:
        print("候选股不足")
        return pd.DataFrame()

    # 过滤到候选池
    fin_pool = financials_df[financials_df["stock_code"].isin(pool_codes)]

    if stock_daily_df is not None:
        daily_pool = stock_daily_df[stock_daily_df["stock_code"].isin(pool_codes)]
    else:
        daily_pool = _load_stock_daily_from_db(pool_codes)

    cm_pool = concept_map_df[concept_map_df["stock_code"].isin(pool_codes)]

    # ———— 第一层: 去伪 ————
    print("\n[1/3] 好公司因子 (去伪 + 择优)...")
    from factors.stock_quality import calc_quality_factor
    quality = calc_quality_factor(fin_pool, cm_pool)

    if quality.empty:
        print("质量因子计算失败")
        return pd.DataFrame()

    n_fake = quality["is_fake_concept"].sum() if "is_fake_concept" in quality.columns else 0
    print(f"  伪概念股(毛利率后20%): {n_fake} 只 → 排除")
    quality_clean = quality[~quality["is_fake_concept"]].copy()

    # ———— 第二层: 打分 ————
    print("[2/3] 好价格 + 好时机因子...")

    # 价值因子
    from factors.stock_value import calc_value_factor
    value = calc_value_factor(fin_pool, daily_pool if not daily_pool.empty else None, cm_pool)

    # 时机因子
    from factors.stock_timing import calc_timing_factor
    timing = calc_timing_factor(daily_pool if not daily_pool.empty else pd.DataFrame(),
                                concept_index_df, cm_pool)

    # 硬止损: 回撤 > 15%
    if not timing.empty and "is_drawdown" in timing.columns:
        n_dd = timing["is_drawdown"].sum()
        print(f"  大幅回撤(>15%): {n_dd} 只 → 排除")
        timing_clean = timing[~timing["is_drawdown"]]
    else:
        timing_clean = timing

    # 合并三因子
    scores = quality_clean.merge(
        value[["stock_code", "value_score"]],
        on="stock_code", how="inner"
    )
    scores = scores.merge(
        timing_clean[["stock_code", "timing_score"]],
        on="stock_code", how="inner"
    )

    if scores.empty:
        print("无通过筛选的个股")
        return pd.DataFrame()

    print(f"  通过筛选: {len(scores)} 只")

    # 权重: Q=45%, V=35%, T=20%
    w_q, w_v, w_t = 0.45, 0.35, 0.20

    for c in ["quality_score", "value_score", "timing_score"]:
        scores[c] = scores[c].fillna(0)

    scores["total_score"] = (
        scores["quality_score"] * w_q +
        scores["value_score"] * w_v +
        scores["timing_score"] * w_t
    )
    scores["total_score"] = compute_zscore(scores["total_score"])

    # ———— 第三层: 概念内精选 ————
    print("[3/3] 概念内精选...")

    if "concept_name" in scores.columns:
        scores["concept_rank"] = scores.groupby("concept_name")["total_score"].rank(
            ascending=False, method="dense"
        )
        # 每个概念取 Top N
        final = scores[scores["concept_rank"] <= STOCK_TOP_N].copy()
        # 去重: 同一股票出现在多个概念时, 保留排名更好的
        final = final.sort_values("concept_rank").drop_duplicates(
            subset=["stock_code"], keep="first"
        )
    else:
        scores["concept_name"] = ""
        scores["concept_rank"] = 1
        final = scores.copy()

    final = final.sort_values("total_score", ascending=False).reset_index(drop=True)
    final["rank"] = range(1, len(final) + 1)

    # ———— 补全 stock_name ————
    if "stock_name" not in final.columns or final["stock_name"].isna().all():
        name_lookup = financials_df[["stock_code", "stock_name"]].drop_duplicates("stock_code")
        final = final.drop(columns=["stock_name"], errors="ignore").merge(
            name_lookup, on="stock_code", how="left"
        )
    else:
        missing = final["stock_name"].isna()
        if missing.any():
            name_lookup = financials_df[["stock_code", "stock_name"]].drop_duplicates("stock_code")
            name_lookup.columns = ["stock_code", "stock_name_lookup"]
            final = final.merge(name_lookup, on="stock_code", how="left")
            final.loc[missing, "stock_name"] = final.loc[missing, "stock_name_lookup"]
            final = final.drop(columns=["stock_name_lookup"], errors="ignore")

    # ———— 保存 ————
    _save_scores(final, eval_dt)

    # ———— 打印汇总 ————
    print(f"\n  最终选出: {len(final)} 只个股")
    if "concept_name" in final.columns:
        for cn in final["concept_name"].unique():
            subset = final[final["concept_name"] == cn]
            print(f"  [{cn}] {len(subset)}只: " +
                  ", ".join(f"{r['stock_code']} {r.get('stock_name','')}"
                          for _, r in subset.head(STOCK_TOP_N).iterrows()))

    return final


def _load_financials_from_db() -> pd.DataFrame:
    """从数据库加载最新财报"""
    from db.models import StockFinancials
    session = get_session()
    query = session.query(StockFinancials).order_by(StockFinancials.report_date.desc())
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    if not df.empty:
        df["report_date"] = pd.to_datetime(df["report_date"])
    return df


def _load_stock_daily_from_db(codes: list) -> pd.DataFrame:
    """从数据库加载个股日线"""
    from db.models import StockDaily
    session = get_session()
    query = session.query(StockDaily).filter(
        StockDaily.stock_code.in_(list(codes)[:500])
    )
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    if not df.empty:
        df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def _load_concept_index_from_db() -> pd.DataFrame:
    """从数据库加载概念板块指数日线"""
    session = get_session()
    query = session.query(ConceptIndexDaily)
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    if not df.empty:
        df["trade_date"] = pd.to_datetime(df["trade_date"])
    return df


def _save_scores(scores: pd.DataFrame, eval_dt):
    """写入数据库（去重后）"""
    # 去重: 同一股票在同一日期只保留最高总分
    scores = scores.sort_values("total_score", ascending=False)
    scores = scores.drop_duplicates(subset=["stock_code"], keep="first")

    session = get_session()
    session.query(StockScores).filter(StockScores.eval_date == eval_dt).delete()

    for _, row in scores.iterrows():
        session.add(StockScores(
            eval_date=eval_dt,
            stock_code=str(row.get("stock_code", "")),
            stock_name=str(row.get("stock_name", "")),
            concept_name=str(row.get("concept_name", "")),
            quality_score=float(row.get("quality_score", 0) or 0),
            value_score=float(row.get("value_score", 0) or 0),
            timing_score=float(row.get("timing_score", 0) or 0),
            total_score=float(row.get("total_score", 0) or 0),
            rank=int(row.get("rank", 0) or 0),
            concept_rank=int(row.get("concept_rank", 0) or 0),
        ))
    session.commit()
    session.close()
    print(f"  已保存 {len(scores)} 条评分到数据库")


def get_latest_stock_scores(top_n: int = 50) -> pd.DataFrame:
    """获取最新一期个股评分"""
    session = get_session()
    query = session.query(StockScores).order_by(StockScores.eval_date.desc())
    df = pd.read_sql(query.statement, session.bind)
    session.close()
    if df.empty:
        return pd.DataFrame()
    latest_date = df["eval_date"].max()
    return df[df["eval_date"] == latest_date].sort_values("rank").head(top_n)
