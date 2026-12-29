"""Mode Sequence History — Stocke toutes les décisions de mode de l'IA autonome."""

from sqlalchemy import (
    Column, Integer, Float, DateTime, ForeignKey,
    String, Boolean, Text, Index
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.core.database import Base


class ModeSequenceHistory(Base):
    """
    Enregistre chaque décision de mode (Mode 1 / Mode 2) faite par la ModeSequenceAI.

    Cette table est la source de vérité complète pour:
    - L'historique des séquences de modes sélectionnés (par saison)
    - Les résultats obtenus avec chaque mode
    - Le raisonnement de l'IA pour chaque décision
    - L'apprentissage des erreurs passées
    """

    __tablename__ = "mode_sequence_history"
    __table_args__ = (
        Index("ix_mode_seq_season_matchday", "season_id", "matchday"),
        Index("ix_mode_seq_season_id", "season_id"),
    )

    id = Column(Integer, primary_key=True, index=True)

    # Identifiants
    season_id = Column(Integer, ForeignKey("seasons.id"), nullable=False, index=True)
    matchday = Column(Integer, nullable=False, index=True)

    # Décision de mode
    mode_type = Column(Integer, nullable=False)           # 1 (NORMAL) ou 2 (INVERTED)
    target_outcome = Column(String(1), nullable=False)    # 'V' ou 'N' (résultat ciblé)

    # Résultat de cette journée
    hits = Column(Integer, nullable=True)                 # Prédictions correctes (0, 1, 2)
    total = Column(Integer, nullable=True)                # Nombre total de prédictions

    # Contexte séquentiel utilisé pour la décision
    # JSON: [{"matchday": N, "mode_type": 1, "target": "N", "hits": 1, "total": 2}, ...]
    sequence_context = Column(Text, nullable=True)

    # Métadonnées de la décision IA
    ai_confidence = Column(Float, nullable=True)          # Confiance 0.0–1.0
    ai_recommended_mode = Column(Integer, nullable=True)  # Mode recommandé par l'IA
    ai_reasoning = Column(Text, nullable=True)            # Explication JSON du raisonnement

    # Données des séquences analysées
    mode1_score = Column(Float, nullable=True)            # Score Mode 1 calculé
    mode2_score = Column(Float, nullable=True)            # Score Mode 2 calculé
    sequence_matches_found = Column(Integer, nullable=True)  # Nombre d'occurrences trouvées

    # Suivi des erreurs
    is_error = Column(Boolean, nullable=True)             # True si hits == 0
    error_penalty_applied = Column(Float, nullable=True)  # Pénalité appliquée

    # Timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now(), index=True)
    settled_at = Column(DateTime(timezone=True), nullable=True)   # Quand le résultat a été enregistré

    # Relations
    season = relationship("Season")
