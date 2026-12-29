"""Persisted Top2 selections (the exact picks shown to the user)."""

from sqlalchemy import Column, Integer, Float, DateTime, ForeignKey, String, Boolean, UniqueConstraint, Index
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.core.database import Base


class Top2Selection(Base):
    """
    Stores the exact Top2 pick chosen at the time it was shown.

    Why: if the selector learns/changes, recomputing Top2 for past matchdays
    will drift. This table is the source of truth for Top2 results/stats.
    """

    __tablename__ = "top2_selections"
    __table_args__ = (
        UniqueConstraint("season_id", "match_id", name="uq_top2_season_match"),
        Index("ix_top2_season_matchday", "season_id", "matchday"),
    )

    id = Column(Integer, primary_key=True, index=True)

    season_id = Column(Integer, ForeignKey("seasons.id"), nullable=False, index=True)
    matchday = Column(Integer, nullable=False, index=True)
    match_id = Column(Integer, ForeignKey("matches.id"), nullable=False, index=True)

    # Selected outcome from Top2 (ML outcome): V / N / D
    outcome = Column(String(1), nullable=False)
    odds = Column(Float, nullable=False)
    selection_rank = Column(Integer, nullable=False, default=1)
    is_alternative = Column(Boolean, nullable=True, default=False)  # True si Alternative, False si Top 2 IA

    # Mode N utilisé pour cette sélection (NORMAL, INVERTED, HYBRID)
    n_mode = Column(String(10), nullable=True, default="NORMAL")

    # ML diagnostics (optional, but useful for debugging)
    ml_probability = Column(Float, nullable=True)  # adjusted
    ml_probability_raw = Column(Float, nullable=True)
    ml_error_penalty = Column(Float, nullable=True)
    ml_pattern_bonus = Column(Float, nullable=True)

    # Settlement info (optional cache)
    is_correct = Column(Boolean, nullable=True)
    profit_loss = Column(Integer, nullable=True)
    settled_at = Column(DateTime(timezone=True), nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)

    season = relationship("Season")
    match = relationship("Match")
