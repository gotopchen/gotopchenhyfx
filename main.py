"""
CLI 入口 — 手动触发数据更新、因子计算、回测、Dashboard
"""

import sys
import argparse
import pandas as pd
from db.engine import init_db


def cmd_init(_args):
    """初始化数据库"""
    init_db()
    print("数据库初始化完成。")


def cmd_fetch(_args):
    """拉取数据"""
    from data.fetcher import (
        fetch_sw_industry_map, fetch_industry_index_daily,
        fetch_north_flow_daily, fetch_all_macro,
    )
    from db.engine import get_session
    from db.models import IndustryIndexDaily, NorthFlowDaily, MacroMonthly

    session = get_session()

    # 获取申万行业映射
    print("申万行业列表获取中...")
    sw_map = fetch_sw_industry_map()
    if not sw_map:
        print("错误: 无法获取申万行业列表，退出")
        session.close()
        return

    print(f"获取到 {len(sw_map)} 个申万一级行业，开始拉取指数日线...")

    count = 0
    total = len(sw_map)
    for code, name in sw_map.items():
        try:
            df = fetch_industry_index_daily(code, start_date="20200101")
            if df.empty:
                print(f"  [{count+1}/{total}] {name}({code}): 无数据")
                continue

            from data.cleaner import clean_index_data
            df = clean_index_data(df)

            batch = []
            for _, row in df.iterrows():
                batch.append(IndustryIndexDaily(
                    trade_date=row.get("trade_date"),
                    industry_code=code,
                    industry_name=name,
                    open=row.get("open"),
                    high=row.get("high"),
                    low=row.get("low"),
                    close=row.get("close"),
                    volume=row.get("volume"),
                    amount=row.get("amount"),
                    change_pct=row.get("change_pct"),
                ))
            session.add_all(batch)
            session.commit()
            count += 1
            print(f"  [{count}/{total}] {name}({code}): {len(batch)} 条")
        except Exception as e:
            session.rollback()
            print(f"  [{count+1}/{total}] {name}({code}): 失败 - {e}")

    print(f"行业指数: 完成 {count}/{total} 个行业")

    # 概念板块 (同花顺)
    from config import HOT_CONCEPTS
    from data.fetcher import fetch_concept_index_daily, fetch_concept_list
    from db.models import ConceptIndexDaily

    print(f"\n拉取概念板块数据 (关注 {len(HOT_CONCEPTS)} 个)...")
    c_count = 0
    c_total = len(HOT_CONCEPTS)

    # 先尝试获取概念板块列表建立 code→name 映射
    concept_codes = {}
    try:
        clist = fetch_concept_list()
        if not clist.empty and "concept_name" in clist.columns and "concept_code" in clist.columns:
            for _, row in clist.iterrows():
                concept_codes[row["concept_name"]] = row["concept_code"]
            print(f"获取到 {len(concept_codes)} 个概念板块代码")
    except Exception:
        pass

    for name in HOT_CONCEPTS:
        try:
            df = fetch_concept_index_daily(name, start_date="20200101")
            if df.empty:
                continue

            from data.cleaner import clean_index_data
            # 重命名 concept_name → 适合 cleaner (cleaner 用 id_col)
            df = df.rename(columns={"concept_name": "industry_name"})
            df = clean_index_data(df)
            df = df.rename(columns={"industry_name": "concept_name"})

            code = concept_codes.get(name, "")
            batch = []
            for _, row in df.iterrows():
                batch.append(ConceptIndexDaily(
                    trade_date=row.get("trade_date"),
                    concept_code=code,
                    concept_name=name,
                    open=row.get("open"),
                    high=row.get("high"),
                    low=row.get("low"),
                    close=row.get("close"),
                    volume=row.get("volume"),
                    amount=row.get("amount"),
                    change_pct=row.get("change_pct"),
                ))
            session.add_all(batch)
            session.commit()
            c_count += 1
            if c_count % 10 == 0:
                print(f"  概念 [{c_count}/{c_total}] {name}: {len(batch)} 条")
        except Exception as e:
            session.rollback()

    print(f"概念板块: 完成 {c_count}/{c_total} 个")

    # 北向资金
    print("拉取北向资金...")
    try:
        north = fetch_north_flow_daily()
        batch = []
        for _, row in north.iterrows():
            batch.append(NorthFlowDaily(
                trade_date=row.get("trade_date"),
                net_inflow=row.get("net_inflow") if pd.notna(row.get("net_inflow")) else None,
                buy_amount=row.get("buy_amount") if pd.notna(row.get("buy_amount")) else None,
                sell_amount=row.get("sell_amount") if pd.notna(row.get("sell_amount")) else None,
                balance=row.get("balance") if pd.notna(row.get("balance")) else None,
            ))
        session.add_all(batch)
        session.commit()
        print(f"北向资金: {len(batch)} 条")
    except Exception as e:
        session.rollback()
        print(f"北向资金失败: {e}")

    # 宏观数据
    print("拉取宏观数据...")
    try:
        macro = fetch_all_macro()
        batch = []
        for _, row in macro.iterrows():
            batch.append(MacroMonthly(
                stat_date=row.get("stat_date"),
                indicator=row.get("indicator"),
                value=row.get("value") if pd.notna(row.get("value")) else None,
            ))
        session.add_all(batch)
        session.commit()
        print(f"宏观数据: {len(batch)} 条")
    except Exception as e:
        session.rollback()
        print(f"宏观数据失败: {e}")

    session.close()
    print("数据拉取完成。")


def cmd_score(_args):
    """运行综合评分"""
    from engine.scorer import run_scoring
    run_scoring()
    print("行业综合评分完成。")

    from engine.concept_scorer import run_concept_scoring
    run_concept_scoring()
    print("概念板块综合评分完成。")


def cmd_backtest(_args):
    """运行回测"""
    from engine.backtest import run_backtest
    run_backtest()
    print("行业回测完成。")

    from engine.concept_backtest import run_concept_backtest
    run_concept_backtest()
    print("概念板块回测完成。")


def cmd_dashboard(_args):
    """启动 Dashboard"""
    import subprocess
    subprocess.run([sys.executable, "-m", "streamlit", "run",
                    "dashboard/app.py"])


def cmd_fetch_stocks(_args):
    """拉取个股日线 + 财报数据"""
    from data.stock_fetcher import fetch_financial_statements, fetch_stock_batch_daily
    from data.stock_fetcher import match_concepts_to_stocks
    from db.engine import get_session
    from db.models import StockFinancials, StockDaily

    session = get_session()

    # 1. 财报数据
    print("拉取全市场财报...")
    fin = fetch_financial_statements()
    if fin.empty:
        print("财报数据获取失败")
        session.close()
        return

    batch = []
    for _, row in fin.iterrows():
        try:
            batch.append(StockFinancials(
                report_date=row.get("report_date"),
                stock_code=str(row.get("stock_code", "")),
                stock_name=str(row.get("stock_name", "")),
                revenue=float(row.get("revenue", 0) or 0),
                operating_cost=float(row.get("operating_cost", 0) or 0),
                operating_profit=float(row.get("operating_profit", 0) or 0),
                net_profit=float(row.get("net_profit", 0) or 0),
                total_assets=float(row.get("total_assets", 0) or 0),
                total_liabilities=float(row.get("total_liabilities", 0) or 0),
                shareholder_equity=float(row.get("shareholder_equity", 0) or 0),
                ocf=float(row.get("ocf", 0) or 0),
                roe=float(row.get("roe", 0) or 0),
                roic=float(row.get("roic", 0) or 0),
                gross_margin=float(row.get("gross_margin", 0) or 0),
                net_margin=float(row.get("net_margin", 0) or 0),
                revenue_yoy=float(row.get("revenue_yoy", 0) or 0),
                net_profit_yoy=float(row.get("net_profit_yoy", 0) or 0),
                ocf_to_np=float(row.get("ocf_to_np", 0) or 0),
                debt_ratio=float(row.get("debt_ratio", 0) or 0),
                nopat=float(row.get("nopat", 0) or 0),
                invested_capital=float(row.get("invested_capital", 0) or 0),
            ))
        except Exception:
            continue

    # 清除旧数据
    session.query(StockFinancials).delete()
    session.add_all(batch)
    session.commit()
    print(f"财报数据: {len(batch)} 条已入库")

    # 2. 概念关键词匹配 → 确定需要拉取的个股池
    concept_map = match_concepts_to_stocks(fin)
    target_codes = concept_map["stock_code"].unique().tolist() if not concept_map.empty else fin["stock_code"].head(100).tolist()
    print(f"目标个股池: {len(target_codes)} 只")

    # 3. 拉取个股日线 (限制数量)
    max_stocks = min(len(target_codes), 300)
    print(f"拉取个股日线 (前 {max_stocks} 只)...")
    daily = fetch_stock_batch_daily(target_codes[:max_stocks], start_date="20250101")

    if not daily.empty:
        session.query(StockDaily).delete()
        batch_d = []
        for _, row in daily.iterrows():
            try:
                batch_d.append(StockDaily(
                    trade_date=row.get("trade_date"),
                    stock_code=str(row.get("stock_code", "")),
                    open=float(row.get("open", 0) or 0),
                    high=float(row.get("high", 0) or 0),
                    low=float(row.get("low", 0) or 0),
                    close=float(row.get("close", 0) or 0),
                    volume=float(row.get("volume", 0) or 0),
                    amount=float(row.get("amount", 0) or 0),
                    turnover=float(row.get("turnover", 0) or 0),
                    change_pct=float(row.get("change_pct", 0) or 0),
                ))
            except Exception:
                continue
        session.add_all(batch_d)
        session.commit()
        print(f"个股日线: {len(batch_d)} 条已入库")
    else:
        print("个股日线: 无数据 (将从财报直接评分)")

    session.close()
    print("个股数据拉取完成。")


def cmd_score_stocks(_args):
    """运行个股三因子评分"""
    from engine.stock_scorer import run_stock_scoring
    from engine.concept_scorer import get_latest_concept_scores

    # 获取最新一期 Top 5 热门概念
    concept_scores = get_latest_concept_scores()
    if not concept_scores.empty:
        top_concepts = concept_scores.nlargest(5, "total_score")["concept_name"].tolist()
        print(f"Top 5 热门概念: {top_concepts}")
    else:
        top_concepts = None
        print("无概念评分数据，使用全市场选股")

    result = run_stock_scoring(top_concepts=top_concepts)

    if not result.empty:
        print(f"\nTop 10 个股:")
        top10 = result.nlargest(10, "total_score")[
            ["rank", "stock_code", "stock_name", "concept_name",
             "total_score", "quality_score", "value_score", "timing_score"]
        ]
        for _, row in top10.iterrows():
            print(f"  #{int(row['rank']):2d} {row['stock_code']} {row['stock_name']:6s} "
                  f"[{row['concept_name']:8s}] "
                  f"总分:{row['total_score']:+.3f} "
                  f"Q:{row['quality_score']:+.3f} "
                  f"V:{row['value_score']:+.3f} "
                  f"T:{row['timing_score']:+.3f}")
    else:
        print("未生成个股评分")


def main():
    parser = argparse.ArgumentParser(description="A股行业资金流向预测系统")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("init", help="初始化数据库")
    subparsers.add_parser("fetch", help="拉取行业/概念数据")
    subparsers.add_parser("fetch-stocks", help="拉取个股数据 (日线+财报)")
    subparsers.add_parser("score", help="运行行业/概念综合评分")
    subparsers.add_parser("score-stocks", help="运行个股三因子评分")
    subparsers.add_parser("backtest", help="运行回测")
    subparsers.add_parser("dashboard", help="启动 Dashboard")

    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        return

    cmds = {
        "init": cmd_init,
        "fetch": cmd_fetch,
        "fetch-stocks": cmd_fetch_stocks,
        "score": cmd_score,
        "score-stocks": cmd_score_stocks,
        "backtest": cmd_backtest,
        "dashboard": cmd_dashboard,
    }
    cmds[args.command](args)


if __name__ == "__main__":
    main()
