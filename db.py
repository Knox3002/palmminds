# db.py

from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime
import os
from typing import Generator

# ---------------- Database Configuration ----------------
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./app.db")

# SQLite needs check_same_thread=False
if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
else:
    engine = create_engine(DATABASE_URL)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# ---------------- ORM Models ----------------
class DocumentMeta(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)
    chunk_id = Column(String, index=True)
    metadata_text = Column(Text)  # Renamed from "metadata"
    created_at = Column(DateTime, default=datetime.utcnow)


class Booking(Base):
    __tablename__ = "bookings"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False)
    email = Column(String, nullable=False)
    date = Column(String, nullable=False)  # store as ISO string
    time = Column(String, nullable=False)  # store as HH:MM
    created_at = Column(DateTime, default=datetime.utcnow)


# ---------------- Functions ----------------
def create_tables() -> None:
    """Create all database tables."""
    Base.metadata.create_all(bind=engine)
    print("✅ Tables created successfully!")


def get_db() -> Generator:
    """Provide a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()