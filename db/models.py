"""ORM 模型定义"""

from sqlalchemy import (
    Column, Integer, String, Float, Date, DateTime, Text, Index, UniqueConstraint
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class IndustryIndexDaily(Base):
    __tablename__ = "industry_index_daily"
    __table_args__ = (
        UniqueConstraint("trade_date", "industry_code", name="uq_idx_date_code"),
        Index("ix_idx_date", "trade_date"),
        Index("ix_idx_name", "industry_name"),
    )

    id        = Column(Integer, primary_key=True, autoincrement=True)
    trade_date    = Column(Date, nullable=False)
    industry_code = Column(String(20), nullable=False)
    industry_name = Column(String(50), nullable=False)
    open    = Column(Float)
    high    = Column(Float)
    low     = Column(Float)
    close   = Column(Float)
    volume  = Column(Float)
    amount  = Column(Float)
    change_pct = Column(Float)  # 涨跌幅


class ConceptIndexDaily(Base):
    __tablename__ = "concept_index_daily"
    __table_args__ = (
        UniqueConstraint("trade_date", "concept_code", name="uq_conc_date_code"),
        Index("ix_conc_date", "trade_date"),
        Index("ix_conc_name", "concept_name"),
    )

    id           = Column(Integer, primary_key=True, autoincrement=True)
    trade_date   = Column(Date, nullable=False)
    concept_code = Column(String(20), nullable=False)
    concept_name = Column(String(50), nullable=False)
    open    = Column(Float)
    high    = Column(Float)
    low     = Column(Float)
    close   = Column(Float)
    volume  = Column(Float)
    amount  = Column(Float)
    change_pct = Column(Float)


class IndustryFundFlow(Base):
    __tablename__ = "industry_fund_flow"
    __table_args__ = (
        UniqueConstraint("trade_date", "industry_name", name="uq_ff_date_name"),
        Index("ix_ff_date", "trade_date"),
    )

    id       = Column(Integer, primary_key=True, autoincrement=True)
    trade_date   = Column(Date, nullable=False)
    industry_name = Column(String(50), nullable=False)
    main_net_inflow      = Column(Float)  # 主力净流入 (万)
    super_large_net_inflow = Column(Float) # 超大单
    large_net_inflow     = Column(Float)  # 大单
    medium_net_inflow    = Column(Float)  # 中单
    small_net_inflow     = Column(Float)  # 小单
    total_amount         = Column(Float)  # 成交额


class NorthFlowDaily(Base):
    __tablename__ = "north_flow_daily"

    id       = Column(Integer, primary_key=True, autoincrement=True)
    trade_date   = Column(Date, nullable=False, unique=True, index=True)
    net_inflow   = Column(Float)  # 北向净流入 (亿)
    buy_amount   = Column(Float)  # 买入金额
    sell_amount  = Column(Float)  # 卖出金额
    balance      = Column(Float)  # 累计净买入余额


class MarginDaily(Base):
    __tablename__ = "margin_daily"
    __table_args__ = (
        UniqueConstraint("trade_date", "industry_name", name="uq_margin_date_name"),
    )

    id              = Column(Integer, primary_key=True, autoincrement=True)
    trade_date      = Column(Date, nullable=False)
    industry_name   = Column(String(50), nullable=False)
    margin_balance  = Column(Float)  # 融资余额 (万)
    short_balance   = Column(Float)  # 融券余额 (万)


class MacroMonthly(Base):
    __tablename__ = "macro_monthly"
    __table_args__ = (
        UniqueConstraint("stat_date", "indicator", name="uq_macro_date_ind"),
    )

    id         = Column(Integer, primary_key=True, autoincrement=True)
    stat_date  = Column(Date, nullable=False)
    indicator  = Column(String(50), nullable=False)  # PMI, CPI, M2, SHIBOR etc.
    value      = Column(Float)
    change_mom = Column(Float)  # 环比
    change_yoy = Column(Float)  # 同比


class FactorScores(Base):
    __tablename__ = "factor_scores"
    __table_args__ = (
        UniqueConstraint("eval_date", "industry_name", "factor_name",
                         name="uq_factor_date_name"),
    )

    id            = Column(Integer, primary_key=True, autoincrement=True)
    eval_date     = Column(Date, nullable=False)
    industry_name = Column(String(50), nullable=False)
    factor_name   = Column(String(30), nullable=False)
    raw_value     = Column(Float)
    zscore        = Column(Float)
    percentile    = Column(Float)


class CompositeScores(Base):
    __tablename__ = "composite_scores"
    __table_args__ = (
        UniqueConstraint("eval_date", "industry_name", name="uq_comp_date_name"),
    )

    id              = Column(Integer, primary_key=True, autoincrement=True)
    eval_date       = Column(Date, nullable=False)
    industry_name   = Column(String(50), nullable=False)
    total_score     = Column(Float)
    rank            = Column(Integer)
    fund_flow_score = Column(Float)
    momentum_score  = Column(Float)
    macro_score     = Column(Float)
    sentiment_score = Column(Float)
    valuation_score = Column(Float)


class CompositeConceptScores(Base):
    __tablename__ = "composite_concept_scores"
    __table_args__ = (
        UniqueConstraint("eval_date", "concept_name", name="uq_compc_date_name"),
    )

    id                  = Column(Integer, primary_key=True, autoincrement=True)
    eval_date           = Column(Date, nullable=False)
    concept_name        = Column(String(50), nullable=False)
    concept_code        = Column(String(20))
    total_score         = Column(Float)
    rank                = Column(Integer)
    fund_flow_score     = Column(Float)
    momentum_score      = Column(Float)
    sentiment_score     = Column(Float)
    # 资金流子因子 (新增)
    inflow_strength     = Column(Float)  # 流入强度
    inflow_accel        = Column(Float)  # 流入加速度
    vol_price_divergence = Column(Float) # 量价背离 ⭐
    north_confirmation  = Column(Float)  # 北向确认


class BacktestResult(Base):
    __tablename__ = "backtest_results"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    trade_date       = Column(Date, nullable=False, index=True)
    portfolio_return = Column(Float)
    benchmark_return = Column(Float)
    holdings         = Column(Text)  # JSON: ["行业1", "行业2", ...]


class ConceptBacktestResult(Base):
    __tablename__ = "concept_backtest_results"

    id               = Column(Integer, primary_key=True, autoincrement=True)
    trade_date       = Column(Date, nullable=False, index=True)
    portfolio_return = Column(Float)
    benchmark_return = Column(Float)
    holdings         = Column(Text)  # JSON: ["概念1", "概念2", ...]


# ======================== 个股表 ========================

class StockDaily(Base):
    """个股日线 OHLCV"""
    __tablename__ = "stock_daily"
    __table_args__ = (
        UniqueConstraint("trade_date", "stock_code", name="uq_sd_date_code"),
        Index("ix_sd_date", "trade_date"),
        Index("ix_sd_code", "stock_code"),
    )

    id         = Column(Integer, primary_key=True, autoincrement=True)
    trade_date = Column(Date, nullable=False)
    stock_code = Column(String(10), nullable=False)
    open       = Column(Float)
    high       = Column(Float)
    low        = Column(Float)
    close      = Column(Float)
    volume     = Column(Float)
    amount     = Column(Float)
    turnover   = Column(Float)   # 换手率
    change_pct = Column(Float)   # 涨跌幅


class StockFinancials(Base):
    """个股季度财务指标 (计算后)"""
    __tablename__ = "stock_financials"
    __table_args__ = (
        UniqueConstraint("report_date", "stock_code", name="uq_sf_date_code"),
        Index("ix_sf_code", "stock_code"),
    )

    id                = Column(Integer, primary_key=True, autoincrement=True)
    report_date       = Column(Date, nullable=False)
    stock_code        = Column(String(10), nullable=False)
    stock_name        = Column(String(20))
    # 原始数据
    revenue           = Column(Float)   # 营业总收入
    operating_cost    = Column(Float)   # 营业成本
    operating_profit  = Column(Float)   # 营业利润
    net_profit        = Column(Float)   # 净利润
    total_assets      = Column(Float)   # 总资产
    total_liabilities = Column(Float)   # 总负债
    shareholder_equity = Column(Float)  # 股东权益
    ocf               = Column(Float)   # 经营性现金流
    # 计算指标
    roe               = Column(Float)   # ROE
    roic              = Column(Float)   # ROIC
    gross_margin      = Column(Float)   # 毛利率
    net_margin        = Column(Float)   # 净利率
    revenue_yoy       = Column(Float)   # 营收同比增速
    net_profit_yoy    = Column(Float)   # 净利润同比增速
    ocf_to_np         = Column(Float)   # 经营现金流/净利润
    debt_ratio        = Column(Float)   # 资产负债率
    nopat             = Column(Float)   # NOPAT
    invested_capital  = Column(Float)   # 投入资本


class StockScores(Base):
    """个股三因子综合评分"""
    __tablename__ = "stock_scores"
    __table_args__ = (
        UniqueConstraint("eval_date", "stock_code", name="uq_ss_date_code"),
        Index("ix_ss_date", "eval_date"),
    )

    id             = Column(Integer, primary_key=True, autoincrement=True)
    eval_date      = Column(Date, nullable=False)
    stock_code     = Column(String(10), nullable=False)
    stock_name     = Column(String(20))
    concept_name   = Column(String(30))   # 所属概念板块
    # 三因子得分
    quality_score  = Column(Float)        # 好公司
    value_score    = Column(Float)        # 好价格
    timing_score   = Column(Float)        # 好时机
    total_score    = Column(Float)        # 综合
    rank           = Column(Integer)       # 总排名
    concept_rank   = Column(Integer)       # 概念内排名
