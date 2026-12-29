"""
DataExtractionEngine - Extract and store match data from Bet261

Handles extraction and storage of:
- Upcoming matches with odds
- Match results
"""

from typing import Dict, Optional
from loguru import logger
from sqlalchemy.orm import Session

from app.models import Match, Team, Season


class DataExtractionEngine:
    """
    Extracts and stores match data from Bet261 scraper.

    Used by PredictionOrchestrator to process raw scraped data
    into structured database records.
    """

    def __init__(self):
        self.logger = logger.bind(component="DataExtractionEngine")

    def process_upcoming_match(self, match_data: Dict, db: Session) -> Optional[Match]:
        """
        Process and store an upcoming match from scraped data.

        Args:
            match_data: Dict with match info (teams, odds, matchday, etc.)
            db: Database session

        Returns:
            Match object or None if failed
        """
        try:
            home_team_name = match_data.get('home_team', '')
            away_team_name = match_data.get('away_team', '')
            matchday = match_data.get('matchday', 0)

            if not home_team_name or not away_team_name:
                return None

            # Get or create teams
            home_team = self._get_or_create_team(home_team_name, db)
            away_team = self._get_or_create_team(away_team_name, db)

            # Get current season
            season = self._get_current_season(db)

            # Check if match already exists
            existing = db.query(Match).filter(
                Match.home_team_id == home_team.id,
                Match.away_team_id == away_team.id,
                Match.matchday == matchday,
                Match.season_id == season.id if season else None
            ).first()

            if existing:
                # Update odds
                existing.odd_home = match_data.get('odd_home', existing.odd_home)
                existing.odd_draw = match_data.get('odd_draw', existing.odd_draw)
                existing.odd_away = match_data.get('odd_away', existing.odd_away)
                existing.bookmaker_margin = self._calculate_margin(
                    existing.odd_home, existing.odd_draw, existing.odd_away
                )
                db.commit()
                return existing

            # Create new match
            match = Match(
                home_team_id=home_team.id,
                away_team_id=away_team.id,
                home_team_name=home_team_name,
                away_team_name=away_team_name,
                matchday=matchday,
                season_id=season.id if season else None,
                odd_home=match_data.get('odd_home'),
                odd_draw=match_data.get('odd_draw'),
                odd_away=match_data.get('odd_away'),
                bookmaker_margin=self._calculate_margin(
                    match_data.get('odd_home'),
                    match_data.get('odd_draw'),
                    match_data.get('odd_away')
                ),
                line_position=match_data.get('line_position', 0),
                is_completed=False
            )

            db.add(match)
            db.commit()
            db.refresh(match)

            return match

        except Exception as e:
            self.logger.error(f"Error processing upcoming match: {e}")
            db.rollback()
            return None

    def process_result(self, result_data: Dict, db: Session) -> Optional[Match]:
        """
        Process and store a match result from scraped data.

        Args:
            result_data: Dict with result info (teams, score, etc.)
            db: Database session

        Returns:
            Match object or None if failed
        """
        try:
            home_team_name = result_data.get('home_team', '')
            away_team_name = result_data.get('away_team', '')
            matchday = result_data.get('matchday', 0)

            if not home_team_name or not away_team_name:
                return None

            # Find existing match
            match = db.query(Match).filter(
                Match.home_team_name == home_team_name,
                Match.away_team_name == away_team_name,
                Match.matchday == matchday
            ).first()

            if not match:
                # Create teams and season
                home_team = self._get_or_create_team(home_team_name, db)
                away_team = self._get_or_create_team(away_team_name, db)
                season = self._get_current_season(db)

                match = Match(
                    home_team_id=home_team.id,
                    away_team_id=away_team.id,
                    home_team_name=home_team_name,
                    away_team_name=away_team_name,
                    matchday=matchday,
                    season_id=season.id if season else None,
                    is_completed=True
                )
                db.add(match)
            else:
                match.is_completed = True

            # Set scores
            match.score_home = result_data.get('score_home', 0)
            match.score_away = result_data.get('score_away', 0)

            # Determine result
            if match.score_home > match.score_away:
                match.result = 'V'
            elif match.score_home < match.score_away:
                match.result = 'D'
            else:
                match.result = 'N'

            db.commit()
            db.refresh(match)

            return match

        except Exception as e:
            self.logger.error(f"Error processing result: {e}")
            db.rollback()
            return None

    def _get_or_create_team(self, team_name: str, db: Session) -> Team:
        """Get existing team or create new one."""
        team = db.query(Team).filter(Team.name == team_name).first()

        if not team:
            team = Team(name=team_name)
            db.add(team)
            db.commit()
            db.refresh(team)

        return team

    def _get_current_season(self, db: Session) -> Optional[Season]:
        """Get current active season."""
        season = db.query(Season).filter(Season.is_active == True).first()

        if not season:
            # Create default season if none exists
            season = Season(
                name="Season 1",
                is_active=True
            )
            db.add(season)
            db.commit()
            db.refresh(season)

        return season

    def _calculate_margin(self, odd_home: float, odd_draw: float, odd_away: float) -> float:
        """Calculate bookmaker margin from odds."""
        if not all([odd_home, odd_draw, odd_away]):
            return 0.08  # Default margin

        try:
            margin = (1/odd_home + 1/odd_draw + 1/odd_away) - 1
            return round(margin, 4)
        except:
            return 0.08
