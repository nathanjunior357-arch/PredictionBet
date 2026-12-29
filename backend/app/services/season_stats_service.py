"""Service for managing season statistics cache."""
from typing import Dict
from loguru import logger
from sqlalchemy.orm import Session

from app.models import Season, SeasonStats, Match, Prediction


class SeasonStatsService:
    """Service to manage cached season statistics.

    Provides fast access to season stats without recalculating
    on every API call. Stats are updated incrementally.
    """

    STAKE = 1000  # Fixed stake per prediction

    def get_or_create_stats(self, season_id: int, db: Session) -> SeasonStats:
        """Get existing stats or create new ones.

        If stats don't exist, calculate them from scratch.
        """
        stats = db.query(SeasonStats).filter(SeasonStats.season_id == season_id).first()

        if stats:
            return stats

        # Create new stats entry
        season = db.query(Season).filter(Season.id == season_id).first()
        if not season:
            raise ValueError(f"Season {season_id} not found")

        stats = SeasonStats(season_id=season_id)
        db.add(stats)
        db.commit()
        db.refresh(stats)

        # Calculate stats from scratch
        self._recalculate_stats(stats, db)

        return stats

    def update_stats_for_matchday(self, season_id: int, matchday: int, db: Session):
        """Update stats after a matchday is verified.

        Performs a FULL recalculation every time to guarantee accuracy.
        This avoids drift caused by incremental accumulation on repeated calls.
        """
        stats = self.get_or_create_stats(season_id, db)

        # Always do a full recalculation — never skip based on last_matchday_updated.
        # This ensures that re-scraping a matchday always produces correct results.
        logger.info(f"Full recalculation triggered for season {season_id} after matchday {matchday} update")
        self._recalculate_stats(stats, db)

    def _recalculate_stats(self, stats: SeasonStats, db: Session):
        """Recalculate all stats from scratch.

        Used when stats are created for the first time or need to be rebuilt.
        Also marks Top 3 selections if they weren't persisted.
        """
        season_id = stats.season_id

        # Get all predictions for this season (not just verified)
        all_predictions = db.query(Prediction).join(Match).filter(
            Match.season_id == season_id
        ).all()

        # Per-matchday Top3 check: ensure every matchday that has predictions
        # gets Top3 selections, even if other matchdays already have them.
        # This handles newly completed matchdays that had no Top3 assigned yet.
        from app.services.top3_selector import Top3Selector
        from collections import defaultdict
        selector = Top3Selector()

        by_matchday: defaultdict = defaultdict(list)
        for pred in all_predictions:
            by_matchday[pred.match.matchday].append(pred)

        any_new_top3 = False
        for md, preds in by_matchday.items():
            md_top3_count = sum(1 for p in preds if p.is_top3_selected)
            if md_top3_count == 0 and preds:
                # This matchday has no Top3 — run selection now
                pred_match_pairs = [(p, p.match) for p in preds]
                selected = selector.select_top3(pred_match_pairs, matchday=md, db=None, persist=False)
                for i, item in enumerate(selected):
                    pred = item['prediction']
                    pred.is_top3_selected = True
                    pred.top3_rank = i + 1
                    pred.top3_score = item['score']
                if selected:
                    any_new_top3 = True
                    logger.info(f"Marked {len(selected)} Top3 for matchday {md} (season {season_id})")

        if any_new_top3:
            db.commit()
            logger.info(f"Top3 backfill committed for season {season_id}")

        # Get all verified predictions (use Match.season_id as the source of truth)
        predictions = db.query(Prediction).join(Match).filter(
            Match.season_id == season_id,
            Prediction.actual_result != None,
            Match.is_completed == True
        ).all()

        if not predictions:
            logger.info(f"No verified predictions found for season {season_id}")
            db.commit()
            return

        # Note: We update the existing stats object instead of deleting it
        # to avoid primary key churn and database locking issues during high concurrency.
        stats.total_predictions = 0
        stats.total_stake = 0
        stats.total_profit = 0.0
        stats.winning_predictions = 0
        stats.top3_predictions = 0
        stats.top3_stake = 0
        stats.top3_profit = 0.0
        stats.top3_winning = 0
        stats.roi = 0.0
        stats.top3_roi = 0.0

        db.flush()
        logger.info(f"Resetting stats fields for in-place recalculation (season {season_id})")

        # Top2 stats MUST match the Top2 picks that were actually shown.
        # Source of truth: persisted Top2Selection rows.
        from app.models.top2_selection import Top2Selection

        persisted_top2 = (
            db.query(Top2Selection)
            .join(Match, Match.id == Top2Selection.match_id)
            .filter(Top2Selection.season_id == season_id, Match.is_completed == True, Match.result != None)
            .all()
        )

        # Calculate GENERAL stats (all verified predictions)
        for pred in predictions:
            match = pred.match
            if not match or not match.result:
                continue

            stats.total_predictions += 1
            stats.total_stake += self.STAKE
            if pred.actual_result == match.result:
                stats.winning_predictions += 1
                stats.total_profit += (self.STAKE * (pred.odds or 0)) - self.STAKE
            else:
                stats.total_profit -= self.STAKE

        stats.roi = (stats.total_profit / stats.total_stake) if stats.total_stake > 0 else 0.0

        # Calculate TOP2 stats (stored in top3_* fields for compatibility)
        top2_predictions = 0
        top2_winning = 0
        top2_profit = 0.0
        top2_stake = 0

        for sel in persisted_top2:
            m = sel.match
            if not m or not getattr(m, "result", None):
                continue
            outcome = sel.outcome
            odds = float(sel.odds or 0.0)
            if not outcome or odds <= 0:
                continue

            top2_predictions += 1
            top2_stake += self.STAKE

            if outcome == m.result:
                top2_winning += 1
                top2_profit += (self.STAKE * odds) - self.STAKE
            else:
                top2_profit -= self.STAKE

        stats.top3_predictions = top2_predictions
        stats.top3_winning = top2_winning
        stats.top3_stake = top2_stake
        stats.top3_profit = float(top2_profit)
        stats.top3_roi = (stats.top3_profit / stats.top3_stake) if stats.top3_stake > 0 else 0.0

        # Update last matchday
        last_match = db.query(Match).filter(
            Match.season_id == season_id,
            Match.is_completed == True
        ).order_by(Match.matchday.desc()).first()

        if last_match:
            stats.last_matchday_updated = last_match.matchday

        db.commit()

        logger.info(f"Recalculated stats for season {season_id}: "
                   f"total={stats.total_predictions} ({stats.total_profit} Ar), "
                   f"top3={stats.top3_predictions} ({stats.top3_profit} Ar)")

    def finalize_season_stats(self, season_id: int, db: Session):
        """Force a full recalculation of season stats."""
        stats = self.get_or_create_stats(season_id, db)
        self._recalculate_stats(stats, db)

        # Mark as final (season is being closed)
        stats.is_final = True
        db.commit()

        return stats

    def get_season_history(self, start_from: int, db: Session) -> Dict:
        """Get season history from cached stats with daily summaries."""
        from datetime import datetime
        from collections import defaultdict

        # Get seasons with stats
        query = db.query(Season).outerjoin(SeasonStats).order_by(Season.season_number.desc())

        if start_from > 0:
            query = query.filter(Season.season_number >= start_from)

        seasons = query.all()

        # Group seasons by date
        seasons_by_date = defaultdict(list)

        for season in seasons:
            # Get or create stats
            stats = self.get_or_create_stats(season.id, db)

            # For the ACTIVE season, recalculate if not finalized
            if season.is_active and not season.is_completed:
                self._recalculate_stats(stats, db)

            # Determine status
            if season.is_active and not season.is_completed:
                status = "En cours"
            elif season.is_completed:
                status = "Terminée"
            else:
                status = "Inactive"

            # Skip empty seasons (except active)
            if stats.total_predictions == 0 and stats.top3_predictions == 0 and season.is_completed:
                continue

            # Get date key
            date_key = season.start_date.strftime('%Y-%m-%d') if season.start_date else '1970-01-01'

            seasons_by_date[date_key].append({
                'season_number': season.season_number,
                'season_id': season.id,
                'is_active': season.is_active,
                'is_completed': season.is_completed,
                'status': status,
                'start_date': season.start_date.isoformat() if season.start_date else None,
                'end_date': season.end_date.isoformat() if season.end_date else None,

                'total_bets': stats.total_predictions,
                'total_stake': stats.total_stake,
                'total_profit': round(stats.total_profit, 2),
                'winning_bets': stats.winning_predictions,
                'roi': round(stats.roi, 4),
                'win_rate': round(stats.winning_predictions / stats.total_predictions, 4) if stats.total_predictions > 0 else 0,

                'filtered_bets': stats.top3_predictions,
                'filtered_stake': stats.top3_stake,
                'filtered_profit': round(stats.top3_profit, 2),
                'filtered_winning_bets': stats.top3_winning,
                'filtered_roi': round(stats.top3_roi, 4),
                'filtered_accuracy': round(stats.top3_winning / stats.top3_predictions, 4) if stats.top3_predictions > 0 else 0,
            })

        # Build history with summaries
        history = []
        sorted_dates = sorted(seasons_by_date.keys(), reverse=True)

        for date_key in sorted_dates:
            date_seasons = seasons_by_date[date_key]

            # Calculate daily summary
            daily_summary = {
                'total_bets': sum(s['total_bets'] for s in date_seasons),
                'total_stake': sum(s['total_stake'] for s in date_seasons),
                'total_profit': sum(s['total_profit'] for s in date_seasons),
                'winning_bets': sum(s['winning_bets'] for s in date_seasons),
                'filtered_bets': sum(s['filtered_bets'] for s in date_seasons),
                'filtered_stake': sum(s['filtered_stake'] for s in date_seasons),
                'filtered_profit': sum(s['filtered_profit'] for s in date_seasons),
                'filtered_winning_bets': sum(s['filtered_winning_bets'] for s in date_seasons),
            }

            # Calculate ROI and accuracy for summary
            daily_summary['roi'] = round(daily_summary['total_profit'] / daily_summary['total_stake'], 4) if daily_summary['total_stake'] > 0 else 0
            daily_summary['filtered_roi'] = round(daily_summary['filtered_profit'] / daily_summary['filtered_stake'], 4) if daily_summary['filtered_stake'] > 0 else 0
            daily_summary['filtered_accuracy'] = round(daily_summary['filtered_winning_bets'] / daily_summary['filtered_bets'], 4) if daily_summary['filtered_bets'] > 0 else 0

            summary_row = {
                'is_summary': True,
                'date': date_key,
                'season_count': len(date_seasons),
                **daily_summary,
                'total_profit': round(daily_summary['total_profit'], 2),
                'filtered_profit': round(daily_summary['filtered_profit'], 2),
            }
            history.append(summary_row)

            for season in date_seasons:
                history.append(season)

        return {
            "seasons": history,
            "total_seasons": len([s for s in history if not s.get('is_summary')]),
            "message": f"{len(history)} saisons trouvées"
        }


# Singleton instance
_service = None

def get_season_stats_service() -> SeasonStatsService:
    """Get singleton instance of SeasonStatsService."""
    global _service
    if _service is None:
        _service = SeasonStatsService()
    return _service
