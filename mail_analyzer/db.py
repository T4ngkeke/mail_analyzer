from datetime import datetime
from sqlalchemy import (Column, Integer, String, DateTime, LargeBinary, Text)
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

DB_URL = "sqlite:///mail_analyzer.db"

engine = create_engine(DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()


class Application(Base):
    __tablename__ = "applications"

    id = Column(Integer, primary_key=True, index=True)
    company_name = Column(String, nullable=True)
    job_title = Column(String, nullable=True)
    status = Column(String, nullable=True)
    embedding = Column(LargeBinary, nullable=True)
    applied_date = Column(DateTime, default=datetime.utcnow)
    last_update = Column(DateTime, default=datetime.utcnow)


class EmailLog(Base):
    __tablename__ = "email_logs"

    id = Column(Integer, primary_key=True, index=True)
    # Gmail message id for deduplication / incremental processing
    message_id = Column(String, nullable=True, index=True)
    application_id = Column(Integer, nullable=True)
    category_label = Column(String, nullable=False)
    raw_content = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db():
    """Create DB tables if they don't exist."""
    Base.metadata.create_all(bind=engine)
