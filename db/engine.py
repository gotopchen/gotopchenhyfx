"""SQLite 连接管理"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from config import DB_PATH

_engine = None
_Session = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(f"sqlite:///{DB_PATH}", echo=False)
    return _engine


def get_session():
    global _Session
    if _Session is None:
        _Session = sessionmaker(bind=get_engine())
    return _Session()


def init_db():
    """创建所有表"""
    from db.models import Base
    Base.metadata.create_all(get_engine())
