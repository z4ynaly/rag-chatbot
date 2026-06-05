from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

DATABASE_URL = "sqlite:///./zanbot.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

Base = declarative_base()


# ── Users ────────────────────────────────────────────────────
class User(Base):
    __tablename__ = "users"

    id       = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    password = Column(String, nullable=False)
    created  = Column(DateTime, default=datetime.utcnow)


# ── Chat messages ─────────────────────────────────────────────
class Message(Base):
    __tablename__ = "messages"

    id        = Column(Integer, primary_key=True, index=True)
    user_id   = Column(Integer, nullable=False)
    role      = Column(String, nullable=False)   # "user" or "bot"
    content   = Column(Text,   nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)


# ── Uploaded PDFs ─────────────────────────────────────────────
class PDFDoc(Base):
    __tablename__ = "pdfs"

    id          = Column(Integer, primary_key=True, index=True)
    user_id     = Column(Integer, nullable=False, index=True)
    filename    = Column(String,  nullable=False)
    file_path   = Column(String,  nullable=False)
    chunk_count = Column(Integer, default=0)
    uploaded_at = Column(DateTime, default=datetime.utcnow)


# Creates all tables if they don't exist
Base.metadata.create_all(bind=engine)


# ── DB session dependency (used in FastAPI routes) ────────────
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()