"""Season statistics model for caching computed stats."""
from sqlalchemy import Column, Integer, Float, DateTime, ForeignKey, Boolean
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.core.database import Base


class SeasonStats(Base):
    """Cached statistics for a season - updated after each match verification.

    This table stores pre-computed statistics to avoid expensive recalculations
    on every API call. Stats are updated incrementally as matches are verified.
    """
    __tablename__ = "season_stats"

    id = Column(Integer, primary_key=True, index=True)
    season_id = Column(Integer, ForeignKey("seasons.id"), nullable=False, unique=True, index=True)

    # === STATS GÉNÉRALES (toutes prédictions vérifiées) ===
    total_predictions = Column(Integer, default=0)  # Nombre total de prédictions vérifiées
    total_stake = Column(Integer, default=0)  # Mise totale en Ariary
    total_profit = Column(Float, default=0.0)  # Profit/perte total en Ariary
    winning_predictions = Column(Integer, default=0)  # Nombre de prédictions correctes
    roi = Column(Float, default=0.0)  # ROI général

    # === STATS TOP 3 (sélections avec cote >= 2.0) ===
    top3_predictions = Column(Integer, default=0)  # Nombre de prédictions Top 3 vérifiées
    top3_stake = Column(Integer, default=0)  # Mise totale Top 3
    top3_profit = Column(Float, default=0.0)  # Profit/perte Top 3
    top3_winning = Column(Integer, default=0)  # Nombre de prédictions Top 3 correctes
    top3_roi = Column(Float, default=0.0)  # ROI Top 3

    # === MÉTADONNÉES ===
    last_matchday_updated = Column(Integer, default=0)  # Dernière journée mise à jour
    is_final = Column(Boolean, default=False)  # True si la saison est terminée
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())

    # Relationships
    season = relationship("Season", back_populates="stats")

    def __repr__(self):
        return f"<SeasonStats(season_id={self.season_id}, total_profit={self.total_profit}, top3_profit={self.top3_profit})>"

    def update_from_prediction(self, pred, match, is_top3: bool, stake: int = 1000):
        """Update stats incrementally when a prediction is verified.

        Args:
            pred: Prediction object (must have is_correct set)
            match: Match object (must have result and odds)
            is_top3: Whether this prediction is in Top 3 selection
            stake: Fixed stake per prediction (default 1000 Ar)
        """
        # Update general stats
        self.total_predictions += 1
        self.total_stake += stake

        if pred.is_correct:
            self.winning_predictions += 1
            # Calculate profit based on odds
            if pred.predicted_result == 'V':
                odds = match.odd_home or 2.0
            elif pred.predicted_result == 'N':
                odds = match.odd_draw or 3.5
            else:
                odds = match.odd_away or 3.0
            profit = (stake * odds) - stake
            self.total_profit += profit
        else:
            self.total_profit -= stake

        # Update ROI
        if self.total_stake > 0:
            self.roi = self.total_profit / self.total_stake

        # Update Top 3 stats if applicable
        if is_top3:
            self.top3_predictions += 1
            self.top3_stake += stake

            if pred.is_correct:
                self.top3_winning += 1
                if pred.predicted_result == 'V':
                    odds = match.odd_home or 2.0
                elif pred.predicted_result == 'N':
                    odds = match.odd_draw or 3.5
                else:
                    odds = match.odd_away or 3.0
                profit = (stake * odds) - stake
                self.top3_profit += profit
            else:
                self.top3_profit -= stake

            # Update Top 3 ROI
            if self.top3_stake > 0:
                self.top3_roi = self.top3_profit / self.top3_stake
