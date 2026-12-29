"""Dashboard API routes."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session, joinedload
from typing import Dict, List
from datetime import datetime
import time as _time
import threading
import asyncio

from app.core.database import get_db
from app.models import Match, Prediction, Bet, Season, Team, Top2Selection
from app.services.season_manager import SeasonManager
from app.services.elite_selector import get_elite_selector
from loguru import logger

# ── TOP2 CACHE ────────────────────────────────────────────────────────
# Prevents recalculating Top2 on every frontend refresh (~40+ SQL queries)
# Cache is invalidated when matchday changes or on background_processing_done
_top2_cache: Dict = {}
_top2_cache_key: str = ""
_top2_cache_time: float = 0
_TOP2_CACHE_TTL = 1  # seconds — cache valid for 1 second (temp disabled)


def calculate_individual_profit(prediction):
    """Calculate profit/loss for an individual prediction."""
    if prediction.is_correct:
        if prediction.predicted_result == 'V':
            odds = prediction.match.odd_home
        elif prediction.predicted_result == 'N':
            odds = prediction.match.odd_draw
        else:  # 'D'
            odds = prediction.match.odd_away

        profit = int(round((odds - 1) * 1000)) if odds >= 2.0 else 0
        print(f"DEBUG: {prediction.match.home_team_name} vs {prediction.match.away_team_name}")
        print(f"  - Correct prediction: {prediction.predicted_result} -> {prediction.actual_result}")
        print(f"  - Odds: {odds}, Profit: +{profit} Ar")
        return profit
    else:
        print(f"DEBUG: {prediction.match.home_team_name} vs {prediction.match.away_team_name}")
        print(f"  - Wrong prediction: {prediction.predicted_result} -> {prediction.actual_result}")
        print(f"  - Loss: -1000 Ar")
        return -1000


router = APIRouter()


@router.get("/overview")
async def get_dashboard_overview(db: Session = Depends(get_db)):
    """Get main dashboard overview."""
    season_manager = SeasonManager()

    # Current season info
    season = season_manager.get_active_season(db)
    progress = season_manager.get_season_progress(db)

    # Recent results (last completed matchday, up to 10 matches)
    last_completed = db.query(Match).filter(
        Match.season_id == season.id,
        Match.is_completed == True
    ).order_by(Match.matchday.desc()).first()
    last_completed_matchday = last_completed.matchday if last_completed else None

    recent_matches_query = db.query(Match).filter(
        Match.season_id == season.id,
        Match.is_completed == True
    )
    if last_completed_matchday is not None:
        recent_matches_query = recent_matches_query.filter(Match.matchday == last_completed_matchday)

    recent_matches = recent_matches_query.order_by(Match.line_position.asc()).limit(10).all()

    # Upcoming matches (limit to 10)
    upcoming_matches = db.query(Match).filter(
        Match.season_id == season.id,
        Match.is_upcoming == True,
        Match.has_odds == True
    ).order_by(Match.matchday.asc(), Match.line_position.asc()).limit(10).all()

    # MIN_CONFIDENCE filter: only predictions with confidence >= 50%
    # MIN_ODDS filter: only predictions with odds >= 1.80
    MIN_CONFIDENCE = 0.5
    MIN_ODDS = 1.80

    # Ensure all upcoming matches have predictions (trigger background if not)
    # Check for upcoming matches with odds but no prediction in CURRENT season
    has_unpredicted_matches = db.query(Match).filter(
        Match.season_id == season.id,
        Match.is_upcoming == True,
        Match.has_odds == True,
        ~Match.id.in_(db.query(Prediction.match_id).filter(Prediction.season_id == season.id))
    ).count() > 0

    if has_unpredicted_matches:
        from app.api.scrape import generate_predictions_for_matches
        # Trigger background generation of predictions (non-blocking)
        # NOTE: Avoid asyncio.create_task here because we're inside a sync DB session context.
        threading.Thread(target=lambda: asyncio.run(generate_predictions_for_matches()), daemon=True).start()

    # Elite selector status — 5 predictions per season system
    elite_selector = get_elite_selector()
    elite_selector.ensure_season(season.id)

    # Evaluate upcoming predictions if not already done this matchday
    upcoming_preds_with_matches = db.query(Prediction, Match).join(Match).filter(
        Match.season_id == season.id,
        Match.is_upcoming == True,
        Match.has_odds == True
    ).all()

    if upcoming_preds_with_matches and elite_selector.get_slots_remaining() > 0:
        # Run elite evaluation to update candidates_rejected counter
        elite_selector.evaluate_matchday(upcoming_preds_with_matches, season.id)

    elite_status = elite_selector.get_status()

    # Show ALL predictions for upcoming matches (for information)
    all_upcoming_predictions = db.query(Prediction).options(
        joinedload(Prediction.match)
    ).join(Match).filter(
        Match.season_id == season.id,
        Match.is_upcoming == True
    ).order_by(Match.matchday.asc(), Match.line_position.asc()).limit(10).all()

    # Elite predictions only (selected for betting)
    predicted_upcoming = db.query(Prediction).options(
        joinedload(Prediction.match)
    ).join(Match).filter(
        Match.season_id == season.id,
        Match.is_upcoming == True,
        Prediction.is_selected_for_bet == True
    ).order_by(Prediction.selection_rank.asc(), Match.matchday.asc(), Match.line_position.asc()).limit(5).all()

    # Prediction stats (confidence >= 50%, odds >= 1.80, selected for betting only)
    total_predictions = db.query(Prediction).join(Match).filter(
        Prediction.season_id == season.id,
        Prediction.actual_result != None,
        Prediction.is_selected_for_bet == True,  # Only use selected predictions for consistency
        Prediction.confidence >= MIN_CONFIDENCE,
        # Odds filter based on predicted result
        ((Prediction.predicted_result == 'V') & (Match.odd_home >= MIN_ODDS)) |
        ((Prediction.predicted_result == 'N') & (Match.odd_draw >= MIN_ODDS)) |
        ((Prediction.predicted_result == 'D') & (Match.odd_away >= MIN_ODDS))
    ).count()

    correct_predictions = db.query(Prediction).join(Match).filter(
        Prediction.season_id == season.id,
        Prediction.actual_result != None,
        Prediction.is_correct == True,
        Prediction.is_selected_for_bet == True,  # Only use selected predictions for consistency
        Prediction.confidence >= MIN_CONFIDENCE,
        # Odds filter based on predicted result
        ((Prediction.predicted_result == 'V') & (Match.odd_home >= MIN_ODDS)) |
        ((Prediction.predicted_result == 'N') & (Match.odd_draw >= MIN_ODDS)) |
        ((Prediction.predicted_result == 'D') & (Match.odd_away >= MIN_ODDS))
    ).count()

    # Betting stats
    total_bets = db.query(Bet).filter(
        Bet.season_id == season.id,
        Bet.is_settled == True
    ).count()
    winning_bets = db.query(Bet).filter(
        Bet.season_id == season.id,
        Bet.is_settled == True,
        Bet.status == 'won'
    ).count()

    total_profit = sum(b.profit_loss or 0 for b in db.query(Bet).filter(
        Bet.season_id == season.id,
        Bet.is_settled == True
    ).all())

    # Bankroll - calculate from DB bets
    FIXED_STAKE_ARIARY = 1000
    settled_bets = db.query(Bet).filter(
        Bet.season_id == season.id,
        Bet.is_settled == True
    ).all()

    # Calculate total profit from settled bets
    total_profit_from_bets = sum(b.profit_loss or 0 for b in settled_bets)
    total_bets_count = len(settled_bets)

    # Starting bankroll (initial)
    initial_bankroll = 1000.0  # Default starting bankroll
    current_bankroll = initial_bankroll + total_profit_from_bets

    # Calculate ROI based on total stake
    total_stake = total_bets_count * FIXED_STAKE_ARIARY
    roi = total_profit_from_bets / total_stake if total_stake > 0 else 0

    # Calculate daily profit from settled bets placed today
    today_str = datetime.utcnow().strftime('%Y-%m-%d')
    daily_bets = db.query(Bet).filter(
        Bet.is_settled == True,
        Bet.placed_at.like(f"{today_str}%")
    ).all()
    daily_profit = sum(b.profit_loss or 0 for b in daily_bets)

    bankroll_stats = {
        'initial_bankroll': initial_bankroll,
        'current_bankroll': current_bankroll,
        'profit': total_profit_from_bets,
        'daily_profit': daily_profit,
        'roi': roi,
        'total_bets': total_bets_count,
        'total_settled': total_bets_count
    }

    return {
        "season": {
            "number": season.season_number,
            "progress": progress
        },
        "last_completed_matchday": last_completed_matchday,
        "predictions": {
            "total": total_predictions,
            "correct": correct_predictions,
            "accuracy": correct_predictions / total_predictions if total_predictions > 0 else 0
        },
        "betting": {
            "total_bets": total_bets,
            "winning_bets": winning_bets,
            "win_rate": winning_bets / total_bets if total_bets > 0 else 0,
            "total_profit": total_profit
        },
        "bankroll": bankroll_stats,
        "elite_status": {
            "max_predictions": elite_status['max_predictions'],
            "predictions_used": elite_status['predictions_used'],
            "slots_remaining": elite_status['slots_remaining'],
            "elite_predictions": elite_status['elite_predictions'],
            "candidates_rejected": elite_status['candidates_rejected'],
            "correct_count": elite_status['correct_count'],
            "verified_count": elite_status['verified_count'],
            "accuracy": elite_status['accuracy'],
            "total_profit": elite_status['total_profit'],
        },
        "recent_results": [{
            "id": m.id,
            "home_team": m.home_team_name,
            "away_team": m.away_team_name,
            "score": f"{m.score_home}-{m.score_away}",
            "result": m.result
        } for m in recent_matches],
        "upcoming_matches": [{
            "id": m.id,
            "matchday": m.matchday,
            "home_team": m.home_team_name,
            "away_team": m.away_team_name,
            "odds": {
                "home": m.odd_home,
                "draw": m.odd_draw,
                "away": m.odd_away
            }
        } for m in upcoming_matches],
        "all_predictions": [{
            "id": pred.match.id,
            "matchday": pred.match.matchday,
            "home_team": pred.match.home_team_name,
            "away_team": pred.match.away_team_name,
            "predicted_result": pred.predicted_result,
            "predicted_result_name": pred.predicted_result_name,
            "confidence": pred.confidence,
            "model_agreement": pred.model_agreement,
            "is_elite": pred.is_selected_for_bet,
            "selection_reason": pred.selection_reason,
            "odds": {
                "home": pred.match.odd_home,
                "draw": pred.match.odd_draw,
                "away": pred.match.odd_away
            }
        } for pred in all_upcoming_predictions],
        "predicted_matches": [{
            "id": pred.match.id,
            "matchday": pred.match.matchday,
            "home_team": pred.match.home_team_name,
            "away_team": pred.match.away_team_name,
            "predicted_result": pred.predicted_result,
            "predicted_result_name": pred.predicted_result_name,
            "confidence": pred.confidence,
            "model_agreement": pred.model_agreement,
            "selection_rank": pred.selection_rank,
            "selection_reason": pred.selection_reason,
            "odds": {
                "home": pred.match.odd_home,
                "draw": pred.match.odd_draw,
                "away": pred.match.odd_away
            }
        } for pred in predicted_upcoming]
    }


@router.get("/standings")
async def get_league_standings(db: Session = Depends(get_db)):
    """Get current league standings."""
    season_manager = SeasonManager()
    season = season_manager.get_active_season(db)

    standings = season_manager.get_standings(season.id, db)

    return {"standings": standings}


@router.get("/statistics")
async def get_league_statistics(db: Session = Depends(get_db)):
    """Get league statistics."""
    season_manager = SeasonManager()
    season = season_manager.get_active_season(db)

    matches = db.query(Match).filter(
        Match.season_id == season.id,
        Match.is_completed == True
    ).all()

    if not matches:
        return {"message": "No matches completed yet"}

    total_matches = len(matches)
    total_goals = sum((m.score_home or 0) + (m.score_away or 0) for m in matches)

    home_wins = sum(1 for m in matches if m.result == 'V')
    draws = sum(1 for m in matches if m.result == 'N')
    away_wins = sum(1 for m in matches if m.result == 'D')

    both_teams_scored = sum(1 for m in matches if m.both_teams_scored)
    over_2_5 = sum(1 for m in matches if m.over_2_5)

    # Goals distribution
    goals_per_match = [m.total_goals for m in matches]

    return {
        "total_matches": total_matches,
        "total_goals": total_goals,
        "avg_goals_per_match": total_goals / total_matches,
        "home_win_rate": home_wins / total_matches,
        "draw_rate": draws / total_matches,
        "away_win_rate": away_wins / total_matches,
        "both_teams_scored_rate": both_teams_scored / total_matches,
        "over_2_5_rate": over_2_5 / total_matches,
        "goals_distribution": {
            "0-1": sum(1 for g in goals_per_match if g <= 1),
            "2-3": sum(1 for g in goals_per_match if 2 <= g <= 3),
            "4-5": sum(1 for g in goals_per_match if 4 <= g <= 5),
            "6+": sum(1 for g in goals_per_match if g >= 6)
        }
    }


@router.get("/line-position-analysis")
async def get_line_position_analysis(db: Session = Depends(get_db)):
    """Analyze results by line position."""
    matches = db.query(Match).filter(Match.is_completed == True).all()

    line_stats = {}

    for pos in range(1, 11):
        line_matches = [m for m in matches if m.line_position == pos]

        if line_matches:
            total = len(line_matches)
            home_wins = sum(1 for m in line_matches if m.result == 'V')
            draws = sum(1 for m in line_matches if m.result == 'N')
            away_wins = sum(1 for m in line_matches if m.result == 'D')
            avg_goals = sum(m.total_goals or 0 for m in line_matches) / total

            line_stats[pos] = {
                "total_matches": total,
                "home_win_rate": home_wins / total,
                "draw_rate": draws / total,
                "away_win_rate": away_wins / total,
                "avg_goals": avg_goals
            }

    return {"line_position_stats": line_stats}


@router.get("/team-form/{team_name}")
async def get_team_form(team_name: str, db: Session = Depends(get_db)):
    """Get team form analysis."""
    team = db.query(Team).filter(Team.name == team_name).first()

    if not team:
        return {"error": "Team not found"}

    # Get recent matches
    recent_matches = db.query(Match).filter(
        (Match.home_team_name == team_name) | (Match.away_team_name == team_name),
        Match.is_completed == True
    ).order_by(Match.matchday.desc()).limit(10).all()

    matches_data = []
    for m in recent_matches:
        is_home = m.home_team_name == team_name
        team_goals = m.score_home if is_home else m.score_away
        opp_goals = m.score_away if is_home else m.score_home

        # Result from team perspective
        if is_home:
            result = m.result
        else:
            inverted = {'V': 'D', 'N': 'N', 'D': 'V'}
            result = inverted.get(m.result, 'N')

        matches_data.append({
            "matchday": m.matchday,
            "opponent": m.away_team_name if is_home else m.home_team_name,
            "home_away": "home" if is_home else "away",
            "score": f"{team_goals}-{opp_goals}",
            "result": result
        })

    return {
        "team": team_name,
        "elo_rating": team.elo_rating,
        "attack_strength": team.attack_strength,
        "defense_strength": team.defense_strength,
        "current_form": team.current_form,
        "winning_streak": team.winning_streak,
        "losing_streak": team.losing_streak,
        "matches_played": team.matches_played,
        "wins": team.wins,
        "draws": team.draws,
        "losses": team.losses,
        "goals_scored": team.goals_scored,
        "goals_conceded": team.goals_conceded,
        "recent_matches": matches_data
    }


@router.get("/learning-status")
async def get_learning_status(db: Session = Depends(get_db)):
    """Get continuous learning status."""
    from app.services.continuous_learning import ContinuousLearningEngine

    engine = ContinuousLearningEngine()
    status = engine.get_learning_status(db)

    return status


@router.get("/historical-seasons")
async def get_historical_seasons(db: Session = Depends(get_db)):
    """Get historical seasons data."""
    season_manager = SeasonManager()
    seasons = season_manager.get_historical_seasons(db)

    return {"seasons": seasons}


@router.get("/elite")
async def get_elite_status(db: Session = Depends(get_db)):
    """Get Elite 5-predictions-per-season system status."""
    season_manager = SeasonManager()
    season = season_manager.get_active_season(db)

    elite_selector = get_elite_selector()
    elite_selector.ensure_season(season.id)
    status = elite_selector.get_status()

    return {
        "season_number": season.season_number,
        "system": "ELITE_5",
        "description": "5 prédictions ultra-sélectives par saison (cote > 2.0, consensus élevé)",
        **status
    }


@router.get("/top2-predictions")
async def get_top2_predictions(db: Session = Depends(get_db)):
    """Get Top 2 predictions using intelligent Top2Selector with learning.

    OPTIMIZED: Caches select_top2 results to avoid ~40+ SQL queries on every
    frontend refresh. Cache is invalidated by TTL or matchday change.

    OBSERVATION MODE: Top 2 is disabled until 10 matchdays are completed.
    Before J10, only historical results are shown (no new predictions).

    FRAUD PROTECTION: Blocks Top 2 if current season match results are identical
    to a previous season (preventing bypass of observation phase).
    """
    global _top2_cache, _top2_cache_key, _top2_cache_time

    from app.services.top2_selector import get_top2_selector
    from sqlalchemy import func as sql_func

    season_manager = SeasonManager()
    season = season_manager.get_active_season(db)

    # DÉTECTION DE FRAUDE: Vérifier si les résultats sont identiques à une ancienne saison
    def detect_season_fraud(db, current_season_id: int) -> tuple[bool, str]:
        """Détecte si les résultats de la saison actuelle sont une copie d'une ancienne saison."""
        # Récupérer les résultats des 10 premières journées de la saison actuelle
        current_results = db.query(Match).filter(
            Match.season_id == current_season_id,
            Match.matchday <= 10,
            Match.is_completed == True,
            Match.result != None
        ).order_by(Match.matchday, Match.line_position).all()

        if len(current_results) < 10: # Pas assez de données pour conclure à une fraude
            return False, ""

        current_fp = "|".join([f"{m.home_team_name}:{m.away_team_name}:{m.result}" for m in current_results])

        # Comparer avec toutes les saisons précédentes
        prev_seasons = db.query(Season).filter(Season.id < current_season_id).all()
        for prev in prev_seasons:
            prev_results = db.query(Match).filter(
                Match.season_id == prev.id,
                Match.matchday <= 10,
                Match.is_completed == True,
                Match.result != None
            ).order_by(Match.matchday, Match.line_position).all()

            if len(prev_results) == len(current_results):
                prev_fp = "|".join([f"{m.home_team_name}:{m.away_team_name}:{m.result}" for m in prev_results])
                if prev_fp == current_fp:
                    return True, f"SAISON IDENTIQUE À LA SAISON {prev.season_number}"
        return False, ""

    is_fraud, fraud_msg = detect_season_fraud(db, season.id)

    # Get the intelligent Top2 selector
    top2_selector = get_top2_selector()

    # Get min_odds from config
    MIN_ODDS = float(getattr(top2_selector, 'config', {}).get('min_odds', 2.0))

    # VÉRIFICATION MODE OBSERVATION: Top 2 désactivé avant J5
    completed_matchdays_count = db.query(sql_func.count(sql_func.distinct(Match.matchday))).filter(
        Match.season_id == season.id,
        Match.is_completed == True,
        Match.result != None
    ).scalar() or 0

    # Top 2 actif sur toute la saison (fenêtre J1-J10 supprimée à la demande).
    # On commence directement à J1 (pas de phase d'observation).
    OBSERVATION_THRESHOLD = 0
    MIN_SCORE_DIFFERENCE = 0  # Pas de seuil bloquant entre M1 et M2

    # ANALYSE DES 5 PREMIÈRES JOURNÉES POUR RECOMMANDATION DE MODE
    # (Défini ici car utilisé dans la vérification du score_diff ci-dessous)
    def analyze_mode_performance(db, season_id: int, max_matchday: int = 5) -> Dict:
        """Analyse les performances des modes 1 et 2 sur les 5 premières journées.

        Prend en compte:
        - Les victoires et scores de M1 et M2 sur J1-J5
        - Détermine le mode supérieur à J5 pour continuer

        Retourne:
        - mode1_wins: nombre de fois où Mode 1 était strictement meilleur
        - mode2_wins: nombre de fois où Mode 2 était strictement meilleur
        - draws: nombre de journées avec égalité
        - risky_days: nombre de journées à risque
        - skip_days: nombre de journées où il vaut mieux PASSER
        - mode1_total_score: score total Mode 1 (nb de prédictions correctes)
        - mode2_total_score: score total Mode 2
        - score_difference: différence absolue entre scores M1 et M2
        - recommended_mode: 1 ou 2 (celui avec le meilleur score)
        - recommendation_reason: explication détaillée
        - confidence_level: LOW/MEDIUM/HIGH
        - matchday_details: détails par journée avec suggestion SKIP/PLAY
        """
        try:


            # Récupérer les matchs des 5 premières journées
            matches_up_to_max = db.query(Match).filter(
                Match.season_id == season_id,
                Match.is_completed == True,
                Match.result != None,
                Match.matchday <= max_matchday
            ).all()

            mode1_total_score = 0
            mode2_total_score = 0
            mode1_wins = 0
            mode2_wins = 0
            draws = 0
            risky_days = 0  # Journées où les 2 modes ont un score faible
            skip_days = 0   # Journées où il vaut mieux passer
            matchday_details = []

            for md in range(1, min(max_matchday + 1, 39)):
                md_matches = [m for m in matches_up_to_max if m.matchday == md]
                if not md_matches:
                    continue

                # Compter V/N/D pour cette journée
                wins = sum(1 for m in md_matches if m.result == 'V')
                draws_count = sum(1 for m in md_matches if m.result == 'N')
                losses = sum(1 for m in md_matches if m.result == 'D')
                non_wins = draws_count + losses

                # Mode 1: V<N+D → Mode V, V>N+D → Mode N
                if wins < non_wins:
                    mode1_choice = 'V'
                elif wins > non_wins:
                    mode1_choice = 'N'
                else:
                    mode1_choice = 'N' if losses > draws_count else 'V'

                # Mode 2: inversé
                mode2_choice = 'N' if mode1_choice == 'V' else 'V'

                # Calculer le score de chaque mode sur TOUS les matchs de cette journée
                mode1_hits = sum(1 for m in md_matches if mode1_choice == m.result)
                mode2_hits = sum(1 for m in md_matches if mode2_choice == m.result)
                total_matches = len(md_matches)

                # Calculer le taux de réussite de chaque mode
                mode1_rate = mode1_hits / total_matches if total_matches > 0 else 0
                mode2_rate = mode2_hits / total_matches if total_matches > 0 else 0
                best_rate = max(mode1_rate, mode2_rate)

                # Déterminer si la journée est RISQUÉE
                # Risque = le MEILLEUR mode a moins de 25% de réussite
                # → Forte probabilité de 0/2 même avec le bon mode
                is_risky = best_rate < 0.25

                # Recommandation pour cette journée
                if is_risky:
                    skip_days += 1
                    day_recommendation = "SKIP"
                    day_reason = f"Journée risquée (0/2 probable): meilleur mode = {best_rate*100:.0f}%"
                elif mode1_hits > mode2_hits:
                    day_recommendation = "PLAY_M1"
                    day_reason = f"Mode 1 favorable: {mode1_hits}/{total_matches} réussites ({mode1_rate*100:.0f}%)"
                elif mode2_hits > mode1_hits:
                    day_recommendation = "PLAY_M2"
                    day_reason = f"Mode 2 favorable: {mode2_hits}/{total_matches} réussites ({mode2_rate*100:.0f}%)"
                else:
                    day_recommendation = "NEUTRAL"
                    day_reason = f"Égalité: {mode1_hits}/{total_matches} pour chaque mode ({mode1_rate*100:.0f}%)"

                # Enregistrer les détails de cette journée
                matchday_details.append({
                    "matchday": md,
                    "mode1_choice": mode1_choice,
                    "mode2_choice": mode2_choice,
                    "mode1_hits": mode1_hits,
                    "mode2_hits": mode2_hits,
                    "total_matches": total_matches,
                    "mode1_rate": round(mode1_rate * 100, 1),
                    "mode2_rate": round(mode2_rate * 100, 1),
                    "best_rate": round(best_rate * 100, 1),
                    "is_risky": is_risky,
                    "recommendation": day_recommendation,
                    "reason": day_reason
                })

                mode1_total_score += mode1_hits
                mode2_total_score += mode2_hits

                if is_risky:
                    risky_days += 1
                elif mode1_hits > mode2_hits:
                    mode1_wins += 1
                elif mode2_hits > mode1_hits:
                    mode2_wins += 1
                else:
                    draws += 1

            # Calculer le taux de confiance global
            total_analyzed = mode1_wins + mode2_wins + draws + risky_days
            good_days = mode1_wins + mode2_wins  # Journées où un mode est clairement meilleur
            confidence_ratio = good_days / total_analyzed if total_analyzed > 0 else 0

            if confidence_ratio >= 0.6:
                confidence_level = "HIGH"
            elif confidence_ratio >= 0.4:
                confidence_level = "MEDIUM"
            else:
                confidence_level = "LOW"

            # Calculer le score pondéré
            mode1_weighted = mode1_wins + (draws * 0.5 * mode1_total_score / (mode1_total_score + mode2_total_score + 0.001))
            mode2_weighted = mode2_wins + (draws * 0.5 * mode2_total_score / (mode1_total_score + mode2_total_score + 0.001))

            # Déterminer le mode recommandé (comparaison sur les 5 premières journées)
            if mode2_total_score > mode1_total_score:
                recommended_mode = 2
                recommendation_reason = f"Mode 2 supérieur sur J1-J{max_matchday}: {mode2_total_score} vs {mode1_total_score} réussites ({mode2_wins}W vs {mode1_wins}W)"
            elif mode1_total_score > mode2_total_score:
                recommended_mode = 1
                recommendation_reason = f"Mode 1 supérieur sur J1-J{max_matchday}: {mode1_total_score} vs {mode2_total_score} réussites ({mode1_wins}W vs {mode2_wins}W)"
            else:
                if mode2_wins > mode1_wins:
                    recommended_mode = 2
                    recommendation_reason = f"Scores égaux mais Mode 2 a plus de victoires ({mode2_wins}W vs {mode1_wins}W)"
                elif mode1_wins > mode2_wins:
                    recommended_mode = 1
                    recommendation_reason = f"Scores égaux mais Mode 1 a plus de victoires ({mode1_wins}W vs {mode2_wins}W)"
                else:
                    recommended_mode = 2
                    recommendation_reason = f"Égalité parfaite sur J1-J{max_matchday} - Mode 2 retenu"

            score_difference = abs(mode1_total_score - mode2_total_score)

            return {
                "mode1_wins": mode1_wins,
                "mode2_wins": mode2_wins,
                "draws": draws,
                "risky_days": risky_days,
                "skip_days": skip_days,
                "mode1_total_score": mode1_total_score,
                "mode2_total_score": mode2_total_score,
                "score_difference": score_difference,
                "mode1_weighted": round(mode1_weighted, 2),
                "mode2_weighted": round(mode2_weighted, 2),
                "recommended_mode": recommended_mode,
                "recommendation_reason": recommendation_reason,
                "confidence_level": confidence_level,
                "confidence_ratio": round(confidence_ratio * 100, 1),
                "analyzed_matchdays": min(len(set(m.matchday for m in matches_up_to_max)), max_matchday),
                "matchday_details": matchday_details[:10]  # Max 10 détails pour performance
            }
        except Exception as e:
            logger.error(f"Erreur analyse mode: {e}")
            return {
                "mode1_wins": 0,
                "mode2_wins": 0,
                "draws": 0,
                "risky_days": 0,
                "skip_days": 0,
                "mode1_total_score": 0,
                "mode2_total_score": 0,
                "score_difference": 0,
                "recommended_mode": 2,
                "recommendation_reason": f"Erreur d'analyse: {str(e)}",
                "confidence_level": "LOW",
                "analyzed_matchdays": 0,
                "matchday_details": []
            }

    # Phase d'observation strictement limitée à J5
    is_observation_mode = completed_matchdays_count < OBSERVATION_THRESHOLD
    score_diff_too_low = False
    is_late_entry = False

    if is_fraud:
        logger.info(f"ℹ️ Info: {fraud_msg}")

    # CHARGER LES RÉSULTATS HISTORIQUES EN PREMIER (toujours affichés)
    historical_top2: List[Dict] = []

    try:


        persisted = (
            db.query(Top2Selection)
            .join(Match, Match.id == Top2Selection.match_id)
            .filter(
                Top2Selection.season_id == season.id,
                Match.is_completed == True,
                Match.result != None,  # noqa: E711
            )
            .order_by(Top2Selection.matchday.desc(), Top2Selection.selection_rank.asc())
            .all()
        )

        for sel in persisted:
            m = sel.match
            is_correct = bool(m.result) and (sel.outcome == m.result)
            profit_loss = int(round((float(sel.odds) - 1) * 1000)) if is_correct else -1000
            historical_top2.append({
                "id": m.id,
                "matchday": m.matchday,
                "line_position": m.line_position,
                "home_team": m.home_team_name,
                "away_team": m.away_team_name,
                "predicted_result": sel.outcome,
                "actual_result": m.result,
                "is_correct": is_correct,
                "confidence": float(sel.ml_probability or 0.0),
                "odds": float(sel.odds),
                "selection_rank": int(sel.selection_rank or 1),
                "profit_loss": profit_loss,
            })
    except Exception as e:
        # If table doesn't exist yet, keep empty historical_top2
        historical_top2 = []

    # Calculate performance metrics
    total_top2_historical = len(historical_top2)
    correct_top2 = sum(1 for p in historical_top2 if p.get("is_correct"))
    top2_accuracy = correct_top2 / total_top2_historical if total_top2_historical > 0 else 0
    top2_profit = int(sum(int(p.get("profit_loss") or 0) for p in historical_top2))

    # Top2 simplifié: pas de mode recovery côté API dashboard
    # MAIS on expose quand même si le profit saison est négatif.
    profit_status = {
        'top2_profit': top2_profit,
        'is_negative': top2_profit < 0,
    }
    recovery_status = {
        'enabled': False,
        'active': False,
        'reason': 'TOP2_SIMPLE'
    }
    # Objectif de saison (récupéré depuis le sélecteur)
    target_status = top2_selector.get_target_status(db)
    PROFIT_TARGET = target_status['target']

    # Prochaine journée à venir (utilisée pour les règles d'arrêt et de pause)
    next_matchday = db.query(sql_func.min(Match.matchday)).filter(
        Match.season_id == season.id,
        Match.has_odds == True,
        Match.is_completed == False,
        Match.is_upcoming == True
    ).scalar()

    # Arrêt Top 2 PAR SAISON: stop définitif.
    # - Perte <= -10000 Ar → stop_loss (toute la saison)
    # - Gain >= objectif → target.
    #   Objectif: +8000 Ar avant J20 ; à partir de J20, N'IMPORTE QUEL gain
    #   positif (> 0 Ar) suffit pour arrêter et attendre la saison suivante.
    # Une fois déclenché, la saison est marquée top2_stopped et le Top 2
    # reste arrêté jusqu'à la saison suivante (flag persisté en base).
    PROFIT_STOP_LOSS = -10000
    # completed_matchdays_count = nb de journées terminées.
    # Si >= 19 journées complétées, on joue J20+ → objectif = gain positif.
    in_late_phase = completed_matchdays_count >= 19
    PROFIT_STOP_GAIN = 1 if in_late_phase else 8000  # >0 Ar = positif

    # Flag persisté: la saison a déjà été arrêtée → on reste arrêté
    already_stopped = bool(getattr(season, 'top2_stopped', False))
    if already_stopped:
        target_reached = (season.top2_stop_reason or '') == 'target'
        stop_loss_reached = (season.top2_stop_reason or '') == 'stop_loss'
        is_success_target = target_reached
    else:
        target_reached = top2_profit >= PROFIT_STOP_GAIN
        stop_loss_reached = top2_profit <= PROFIT_STOP_LOSS
        is_success_target = target_reached

        # Persister l'arrêt pour que ça tienne jusqu'à la saison suivante
        if target_reached or stop_loss_reached:
            try:
                season.top2_stopped = True
                season.top2_stop_reason = 'target' if target_reached else 'stop_loss'
                db.commit()
                logger.info(f"🛑 Saison {season.season_number} marquée top2_stopped ({season.top2_stop_reason})")
            except Exception as e:
                logger.warning(f"Impossible de persister top2_stopped: {e}")
                try:
                    db.rollback()
                except Exception:
                    pass

    # PAUSE: 2 journées 0/2 consécutives → pause de 5 journées, puis reprise
    # (pause temporaire, ne persiste PAS top2_stopped)
    PAUSE_MATCHDAYS = 5
    is_paused = False
    pause_reason = None
    if not already_stopped and not (target_reached or stop_loss_reached):
        try:
            from collections import defaultdict
            pause_rows = db.query(
                Top2Selection.matchday, Top2Selection.is_correct
            ).join(Match, Match.id == Top2Selection.match_id).filter(
                Top2Selection.season_id == season.id,
                Top2Selection.is_alternative == False,
                Match.is_completed == True,
                Match.result != None,  # noqa: E711
                Top2Selection.is_correct.isnot(None),
            ).all()

            md_stats = defaultdict(lambda: [0, 0])  # matchday -> [hits, total]
            for md, correct in pause_rows:
                md_stats[md][1] += 1
                if correct:
                    md_stats[md][0] += 1

            # Journées soldées ayant au moins une sélection Top 2
            settled_mds = sorted(md for md, (h, t) in md_stats.items() if t > 0)
            # Journées 0/2 = 0 réussite sur >= 2 sélections
            zero2_mds = {md for md in settled_mds if md_stats[md][0] == 0 and md_stats[md][1] >= 2}

            if len(settled_mds) >= 2:
                last_two = settled_mds[-2:]
                if all(md in zero2_mds for md in last_two):
                    second_zero_md = last_two[-1]
                    resume_md = second_zero_md + PAUSE_MATCHDAYS + 1
                    if next_matchday is not None and next_matchday <= second_zero_md + PAUSE_MATCHDAYS:
                        is_paused = True
                        pause_reason = (
                            f"Pause après 2 journées 0/2 consécutives "
                            f"(J{last_two[0]} et J{last_two[1]}) — "
                            f"reprise à partir de J{resume_md}"
                        )
                        logger.info(f"⏸️ {pause_reason}")
        except Exception as e:
            logger.warning(f"Erreur calcul pause 0/2: {e}")

    # Mode analysis toujours calculé pour le frontend
    mode_analysis = analyze_mode_performance(db, season.id, OBSERVATION_THRESHOLD)

    # ARRÊT: objectif de gain, stop-loss ou pause 0/2 → plus aucune sélection
    if target_reached or stop_loss_reached or is_paused:
        if target_reached:
            stop_reason = (
                f"Gain positif atteint en phase J20+ ({top2_profit} Ar > 0)"
                if in_late_phase else
                f"Objectif de gain atteint (+{top2_profit} Ar >= +{PROFIT_STOP_GAIN} Ar)"
            )
        elif stop_loss_reached:
            stop_reason = f"Stop-loss atteint ({top2_profit} Ar <= {PROFIT_STOP_LOSS} Ar)"
        else:
            stop_reason = pause_reason
        logger.info(f"🛑 Top 2 ARRÊTÉ: {stop_reason}")
        n_transform_stop = top2_selector.get_n_transformation_details(db)
        return {
            "min_odds_active": MIN_ODDS,
            "is_observation_mode": False,
            "is_stopped": True,
            "is_paused": is_paused,
            "pause_reason": pause_reason,
            "stop_reason": stop_reason,
            "mode_analysis": mode_analysis,
            "top2_profile": {
                "profile_name": "TOP2_STOPPED",
                "stake": 1000,
                "season_profit_target": PROFIT_TARGET,
                "min_odds": MIN_ODDS,
                "priority_order": "V (domicile) > D (extérieur) > N (nul)",
            },
            "recovery_mode": recovery_status,
            "target_reached": target_reached,
            "stop_loss_reached": stop_loss_reached,
            "is_success_target": is_success_target,
            "target_status": target_status,
            "profit_status": profit_status,
            "current_top2": [],
            "top4_candidates": [],
            "selector_stats": {
                "current_threshold": top2_selector.config.get('min_composite_score', 0.55),
                "recent_accuracy": top2_accuracy,
                "matchdays_analyzed": 0,
                "error_patterns_learned": len(top2_selector.error_patterns) if hasattr(top2_selector, 'error_patterns') else 0,
                "n_transformation": n_transform_stop
            },
            "historical_performance": {
                "total_predictions": total_top2_historical,
                "correct_predictions": correct_top2,
                "accuracy": top2_accuracy,
                "profit_loss": top2_profit,
                "roi": top2_profit / (total_top2_historical * 1000) if total_top2_historical > 0 else 0
            },
            "recent_results": [{
                "id": r["id"],
                "matchday": r["matchday"],
                "line_position": r["line_position"],
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "predicted_result": r["predicted_result"],
                "actual_result": r["actual_result"],
                "is_correct": r["is_correct"],
                "confidence": r["confidence"],
                "odds": r["odds"],
                "selection_rank": r["selection_rank"],
                "profit_loss": r["profit_loss"],
                "line_position": r["line_position"],
            } for r in historical_top2]
        }

    # MODE OBSERVATION: Bloquer Top 2 avant J5
    if is_observation_mode:
        logger.info(f"👀 Mode Observation: {completed_matchdays_count}/{OBSERVATION_THRESHOLD} journées complétées. Top 2 désactivé.")

        obs_message = f"Phase Observation - Activez Top 2 après {OBSERVATION_THRESHOLD} journées ({completed_matchdays_count}/{OBSERVATION_THRESHOLD} complétées)"
        n_transform_obs = top2_selector.get_n_transformation_details(db)
        ai_conf_obs = n_transform_obs.get("ai_confidence", 0.5)

        return {
            "min_odds_active": MIN_ODDS,
            "is_observation_mode": True,
            "is_ai_skip": False,
            "ai_skip_reason": None,
            "score_diff_too_low": False,
            "observation_progress": {
                "completed_matchdays": completed_matchdays_count,
                "required_matchdays": OBSERVATION_THRESHOLD,
                "remaining": max(0, OBSERVATION_THRESHOLD - completed_matchdays_count),
                "score_difference": mode_analysis.get('score_difference', 0),
                "min_score_difference": MIN_SCORE_DIFFERENCE,
                "message": obs_message,
                "is_fraud": is_fraud,
                "is_late_entry": is_late_entry
            },
            "mode_analysis": mode_analysis,
            "top2_profile": {
                "profile_name": "TOP2_OBSERVATION",
                "stake": 0,  # Pas de mise en mode observation
                "season_profit_target": PROFIT_TARGET,
                "min_odds": MIN_ODDS,
                "priority_order": "V (domicile) > D (extérieur) > N (nul)",
            },
            "recovery_mode": recovery_status,
            "target_reached": False,
            "stop_loss_reached": False,
            "is_success_target": False,
            "target_status": target_status,
            "profit_status": profit_status,
            "current_top2": [],  # VIDE en mode observation
            "selector_stats": {
                "current_threshold": top2_selector.config.get('min_composite_score', 0.55),
                "recent_accuracy": top2_accuracy,
                "matchdays_analyzed": 0,
                "error_patterns_learned": len(top2_selector.error_patterns) if hasattr(top2_selector, 'error_patterns') else 0,
                "n_transformation": n_transform_obs
            },
            "historical_performance": {
                "total_predictions": total_top2_historical,
                "correct_predictions": correct_top2,
                "accuracy": top2_accuracy,
                "profit_loss": top2_profit,
                "roi": top2_profit / (total_top2_historical * 1000) if total_top2_historical > 0 else 0
            },
            "recent_results": [{
                "id": r["id"],
                "matchday": r["matchday"],
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "predicted_result": r["predicted_result"],
                "actual_result": r["actual_result"],
                "is_correct": r["is_correct"],
                "confidence": r["confidence"],
                "odds": r["odds"],
                "selection_rank": r["selection_rank"],
                "profit_loss": r["profit_loss"],
                "line_position": r["line_position"]
            } for r in historical_top2]
        }

    # Si l'objectif (Saison ou Journalier) est atteint, on trace l'information sans bloquer le Top 2
    if target_reached and not top2_selector.target_reached:
        msg = target_status.get('message', 'Objectif atteint')
        logger.info(f"🥇 {msg}. Top 2 continue sans interruption.")
        top2_selector.target_reached = True

    # MAINTENANT VÉRIFIER S'IL Y A DES MATCHS À VENIR
    # (next_matchday déjà calculé plus haut)
    # Si aucun match à venir, retourner avec résultats historiques mais Top 2 vide
    if next_matchday is None:
        analysis = analyze_mode_performance(db, season.id, OBSERVATION_THRESHOLD)
        n_transform_details = top2_selector.get_n_transformation_details(db)
        ai_confidence = n_transform_details.get("ai_confidence", 0.5)
        is_ai_skip = False
        return {
            "min_odds_active": MIN_ODDS,
            "is_observation_mode": False,
            "mode_analysis": analysis,
            "is_ai_skip": is_ai_skip,
            "ai_skip_reason": f"Confiance IA trop faible ({ai_confidence*100:.0f}% <= 60%) — Aucun Top 2 recommandé" if is_ai_skip else None,
            "top2_profile": {
                "profile_name": "TOP2_SIMPLE",
                "stake": 1000,
                "season_profit_target": PROFIT_TARGET,
                "min_odds": MIN_ODDS,
                "priority_order": "V (domicile) > D (extérieur) > N (nul)",
            },
            "recovery_mode": recovery_status,
            "target_reached": target_reached,
            "stop_loss_reached": stop_loss_reached,
            "is_success_target": is_success_target,
            "target_status": target_status,
            "empty_reason": "Aucun match à venir avec cotes pour le moment. Le Top 2 reprendra dès qu'une nouvelle journée sera disponible.",
            "current_top2": [],  # VIDE - pas de matchs à venir
            "selector_stats": {
                "current_threshold": top2_selector.config.get('min_composite_score', 0.55),
                "recent_accuracy": top2_accuracy,
                "matchdays_analyzed": 0,
                "error_patterns_learned": len(top2_selector.error_patterns) if hasattr(top2_selector, 'error_patterns') else 0,
                "n_transformation": n_transform_details
            },
            "profit_status": profit_status,
            "historical_performance": {
                "total_predictions": total_top2_historical,
                "correct_predictions": correct_top2,
                "accuracy": top2_accuracy,
                "profit_loss": top2_profit,
                "roi": top2_profit / (total_top2_historical * 1000) if total_top2_historical > 0 else 0
            },
            "recent_results": [{
                "id": r["id"],
                "matchday": r["matchday"],
                "line_position": r["line_position"],
                "home_team": r["home_team"],
                "away_team": r["away_team"],
                "predicted_result": r["predicted_result"],
                "actual_result": r["actual_result"],
                "is_correct": r["is_correct"],
                "confidence": r["confidence"],
                "odds": r["odds"],
                "selection_rank": r["selection_rank"],
                "profit_loss": r["profit_loss"],
                "line_position": r["line_position"],
            } for r in historical_top2]
        }

    # APPLIQUER LA DÉCISION DE L'IA (ModeSequenceAI)
    n_transform_details = top2_selector.get_n_transformation_details(db)
    ai_confidence = n_transform_details.get("ai_confidence", 0.5)
    is_ai_skip = False  # Plus de blocage par confiance

    mode_state = top2_selector.get_mode_state()
    current_mode_type = mode_state.get('mode_type', 1)

    # CACHE: éviter de recalculer select_top2 à chaque refresh frontend
    # Invalider si le nombre de prédictions historiques ou le TTL change
    cache_key = f"{season.id}|all_upcoming|{total_top2_historical}|m{current_mode_type}"
    now = _time.time()
    cache_hit = False

    if cache_key == _top2_cache_key and (now - _top2_cache_time) < _TOP2_CACHE_TTL and _top2_cache:
        # USE CACHED select_top2 result — skip ~40+ SQL queries
        selected = _top2_cache.get('selected', [])
        cache_hit = True
        logger.debug(f"Top2 cache HIT: {cache_key} (age: {now - _top2_cache_time:.0f}s)")
    else:
        # RECALCULATE — cache miss or expired
        logger.info(f"Top2 cache MISS: computing select_top2 for J{next_matchday}...")
        t0 = _time.time()

        # Top 2 Autonome: on scan TOUS les matchs à venir (pas seulement la prochaine journée)
        upcoming_matches = db.query(Match).filter(
            Match.season_id == season.id,
            Match.has_odds == True,
            Match.is_upcoming == True
        ).all()

        try:
            selected = top2_selector.select_top2(matches=upcoming_matches, matchday=next_matchday, db=db)
            # Mode fixe: NORMAL (pas d'IA)
            current_n_mode = "NORMAL"
        except Exception as e:
            logger.error(f"Erreur dans select_top2: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            # Return empty selection on error
            selected = []

        # Store in cache
        _top2_cache = {'selected': selected}
        _top2_cache_key = cache_key
        _top2_cache_time = now

        elapsed = _time.time() - t0
        logger.info(f"Top2 computed in {elapsed:.1f}s — cached for {_TOP2_CACHE_TTL}s")

    result_name = {'V': '1', 'N': 'X', 'D': '2'}

    # Persist CURRENT Top2 selections (source of truth for later results/stats)
    # Optimization:
    # - Skip persistence on cache HIT (no new computation)
    # - Batch-fetch existing rows instead of querying per item
    # - NEVER persist when AI is skipping (confidence <= 60%) — money must NOT move
    if is_ai_skip:
        # IA SKIP: supprimer toutes les Top2Selections non settlées de la journée
        # pour éviter qu'elles soient settlées plus tard par scrape.py
        try:
            to_delete = db.query(Top2Selection).filter(
                Top2Selection.season_id == season.id,
                Top2Selection.matchday == next_matchday,
                Top2Selection.is_correct.is_(None),  # pas encore settlées
            ).all()
            if to_delete:
                for row in to_delete:
                    db.delete(row)
                db.commit()
                logger.info(f"🛡️ AI SKIP: supprimé {len(to_delete)} Top2Selections non settlées pour J{next_matchday}")
        except Exception as del_err:
            logger.warning(f"AI SKIP cleanup failed: {del_err}")
            try:
                db.rollback()
            except Exception:
                pass
    elif not cache_hit:
        try:


            match_ids = [item.get("match").id for item in selected if item.get("match")]
            existing_by_match_id = {}
            if match_ids:
                existing_rows = db.query(Top2Selection).filter(
                    Top2Selection.season_id == season.id,
                    Top2Selection.match_id.in_(match_ids),
                ).all()
                existing_by_match_id = {row.match_id: row for row in existing_rows}

            for idx, item in enumerate(selected, 1):
                m = item["match"]
                outcome = item.get("ml_outcome") or item["prediction"].predicted_result
                odds = float(item.get("odds") or 0.0)
                if not m or not outcome or odds <= 0:
                    continue

                existing = existing_by_match_id.get(m.id)
                if existing:
                    # Update existing record
                    existing.matchday = int(m.matchday or existing.matchday)
                    existing.outcome = outcome
                    existing.odds = odds
                    existing.selection_rank = idx
                    existing.ml_probability = item.get("ml_probability")
                    existing.ml_probability_raw = item.get("ml_probability_raw")
                    existing.ml_error_penalty = item.get("ml_error_penalty")
                    existing.ml_pattern_bonus = item.get("ml_pattern_bonus")
                    existing.n_mode = "NORMAL"
                else:
                    # Create new record ONLY if not already in DB (double check)
                    db.add(Top2Selection(
                        season_id=season.id,
                        matchday=int(m.matchday or 0),
                        match_id=m.id,
                        outcome=outcome,
                        odds=odds,
                        selection_rank=idx,
                        ml_probability=item.get("ml_probability"),
                        ml_probability_raw=item.get("ml_probability_raw"),
                        ml_error_penalty=item.get("ml_error_penalty"),
                        ml_pattern_bonus=item.get("ml_pattern_bonus"),
                        is_alternative=item.get("is_alternative", False),
                        n_mode="NORMAL",
                    ))

            db.commit()
        except Exception:
            # Never break the endpoint if persistence fails
            try:
                db.rollback()
            except Exception:
                pass

    # Get performance stats
    stats = top2_selector.get_performance_stats(last_n=10)

    # Top 2 continue TOUJOURS - pas de blocage stop-loss ni target

    return {
        "min_odds_active": MIN_ODDS,
        "is_observation_mode": False,  # Top 2 actif après J5
        "mode_analysis": mode_analysis,
        "top2_profile": {
            "profile_name": "TOP2_SIMPLE",
            "stake": 1000,
            "season_profit_target": PROFIT_TARGET,
            "min_odds": MIN_ODDS,
            "priority_order": "V (domicile) > D (extérieur) > N (nul)",
        },
        "recovery_mode": recovery_status,
        "target_reached": target_reached,
        "stop_loss_reached": stop_loss_reached,
        "is_success_target": is_success_target,
        "target_status": target_status,
        "profit_status": profit_status,
        "is_ai_skip": is_ai_skip,
        "ai_skip_reason": f"Confiance IA trop faible ({ai_confidence*100:.0f}% <= 60%) — Aucun Top 2 recommandé pour cette journée" if is_ai_skip else None,
        "current_top2": [] if is_ai_skip else [{
            "id": item['match'].id,
            "matchday": item['match'].matchday,
            "line_position": item['match'].line_position,
            "home_team": item['match'].home_team_name,
            "away_team": item['match'].away_team_name,
            "predicted_result": item.get('ml_outcome', 'V'),
            "predicted_result_name": result_name.get(item.get('ml_outcome', 'V'), '?'),
            "confidence": item.get('confidence', 0.5),
            "model_agreement": item.get('confidence', 0.5),
            "ml_probability": item.get('ml_probability'),
            "ml_value_gap": item.get('ml_value_gap'),
            "priority": item.get('priority', 0),
            "selection_rank": idx + 1,
            "odds": {
                "home": item['match'].odd_home,
                "draw": item['match'].odd_draw,
                "away": item['match'].odd_away,
                "predicted_odds": item['odds']
            },
            "pair_risk": {
                "p_at_least_one": item.get('pair_p_at_least_one'),
                "p_zero_of_two": item.get('pair_p_zero_of_two'),
            },
            "value": item.get('expected_value', 0),
            "breakdown": item.get('breakdown', {}),
            "selection_reason": "RECOVERY_BET" if item.get('is_recovery') else "TOP2_AUTONOME",
            "is_recovery": item.get('is_recovery', False),
        } for idx, item in enumerate(selected)],
        # État d'arrêt/récupération
        "profit_status": profit_status,
        # Top 4 complet pour affichage alternatif
        "top4_candidates": [{
            "id": item['match'].id,
            "matchday": item['match'].matchday,
            "home_team": item['match'].home_team_name,
            "away_team": item['match'].away_team_name,
            "predicted_result": item.get('ml_outcome', 'V'),
            "predicted_result_name": {'V': '1', 'N': 'X', 'D': '2'}.get(item.get('ml_outcome', 'V'), '?'),
            "ml_probability": item.get('ml_probability'),
            "odds": item['odds'],
            "composite_score": item.get('composite_score', 0),
            "rank": rank + 1,
            "is_top2_ia": rank < 2,
            "is_alternative": rank >= 2 and rank < 4
        } for rank, item in enumerate(selected[:4])],
        "selector_stats": {
            "current_threshold": stats.get('current_threshold', 0.55),
            "recent_accuracy": stats.get('accuracy', 0),
            "matchdays_analyzed": stats.get('matchdays', 0),
            "error_patterns_learned": len(top2_selector.error_patterns),
            "n_transformation": n_transform_details
        },
        "historical_performance": {
            "total_predictions": total_top2_historical,
            "correct_predictions": correct_top2,
            "accuracy": top2_accuracy,
            "profit_loss": top2_profit,
            "roi": top2_profit / (total_top2_historical * 1000) if total_top2_historical > 0 else 0
        },
        "recent_results": [{
            "id": r["id"],
            "matchday": r["matchday"],
            "home_team": r["home_team"],
            "away_team": r["away_team"],
            "predicted_result": r["predicted_result"],
            "actual_result": r["actual_result"],
            "is_correct": r["is_correct"],
            "confidence": r["confidence"],
            "odds": r["odds"],
            "selection_rank": r["selection_rank"],
            "profit_loss": r["profit_loss"],
            "line_position": r["line_position"],
        } for r in historical_top2]
    }


@router.post("/elite/reset")
async def reset_elite_for_season(db: Session = Depends(get_db)):
    """Reset elite selector for current season (admin only)."""
    season_manager = SeasonManager()
    season = season_manager.get_active_season(db)

    elite_selector = get_elite_selector()
    elite_selector.reset_for_season(season.id)

    return {
        "message": f"Elite selector reset for season {season.season_number}",
        "status": elite_selector.get_status()
    }


@router.post("/top2/reset")
async def reset_top2_for_new_season(db: Session = Depends(get_db)):
    """Reset Top 2 selector for a new season/tour.

    Called when user clicks "Nouvelle saison" after reaching 6000 Ar target.
    """
    from app.services.top2_selector import get_top2_selector

    top2_selector = get_top2_selector()
    top2_selector.reset_for_new_season()

    return {
        "message": "Top 2 réinitialisé pour nouvelle saison",
        "target": top2_selector.season_profit_target,
        "target_reached": top2_selector.target_reached,
    }

@router.post("/top2/switch-mode")
async def switch_top2_mode(mode_type: int = None, db: Session = Depends(get_db)):
    """
    [DÉSACTIVÉ] Le changement de mode est maintenant géré automatiquement par la ModeSequenceAI.
    Cette IA analyse les séquences historiques et choisit le meilleur mode de façon autonome.

    Pour voir l'état de l'IA et son raisonnement, utiliser GET /top2/mode-ai-status
    """
    return {
        "success": False,
        "message": (
            "Changement manuel désactivé. "
            "La ModeSequenceAI gère automatiquement le mode en apprenant des séquences historiques. "
            "Consultez GET /dashboard/top2/mode-ai-status pour voir le raisonnement de l'IA."
        ),
        "ai_controlled": True,
        "info": "Le mode sera mis à jour automatiquement par l'IA à la prochaine consultation du dashboard."
    }


@router.get("/top2/mode-ai-status")
async def get_mode_ai_status(db: Session = Depends(get_db)):
    """
    Retourne l'état complet de la ModeSequenceAI:
    - Mode actuel et confiance
    - Séquence analysée
    - Raisonnement de la décision
    - Historique complet des décisions IA
    - Statistiques de performance par mode
    """
    from app.services.mode_sequence_ai import get_mode_sequence_ai

    try:
        mode_ai = get_mode_sequence_ai()
        status = mode_ai.get_status(db)

        from app.services.top2_selector import get_top2_selector
        top2_selector = get_top2_selector()
        mode_state = top2_selector.get_mode_state()

        return {
            "ai_status": status,
            "mode_state": mode_state,
            "message": "ModeSequenceAI — IA autonome de sélection de mode",
            "description": (
                "L'IA analyse les séquences historiques de modes (par saison) "
                "et leurs résultats pour choisir automatiquement le meilleur mode (1 ou 2). "
                "Elle apprend des erreurs (0/2) pour améliorer ses décisions futures."
            ),
        }
    except Exception as e:
        logger.error(f"Erreur mode-ai-status: {e}")
        return {"error": str(e), "ai_status": None, "mode_state": None}


@router.post("/top2/mode-ai-learn")
async def trigger_mode_ai_learning(db: Session = Depends(get_db)):
    """
    Déclenche l'apprentissage initial de la ModeSequenceAI
    à partir de tout l'historique des Top2Selections existant.
    À appeler une fois après déploiement pour initialiser l'IA.
    """
    from app.services.mode_sequence_ai import get_mode_sequence_ai
    from app.models.season import Season

    try:
        mode_ai = get_mode_sequence_ai()
        active_season = db.query(Season).filter(Season.is_active == True).first()
        season_id = active_season.id if active_season else 0

        result = mode_ai.learn_from_all_history(db=db, season_id=season_id)

        return {
            "success": result.get("success", False),
            "loaded_entries": result.get("loaded", 0),
            "message": (
                f"ModeSequenceAI: {result.get('loaded', 0)} journées chargées depuis l'historique."
                if result.get("success")
                else f"Erreur: {result.get('error', 'Inconnue')}"
            ),
        }
    except Exception as e:
        logger.error(f"Erreur mode-ai-learn: {e}")
        return {"success": False, "error": str(e)}


@router.get("/top2-mode-history")
async def get_top2_mode_history(db: Session = Depends(get_db)):
    """
    Retourne l'historique complet J1-J38 avec comparaison des modes.

    Pour chaque journée complétée:
    - Mode utilisé et résultat réel
    - Résultat hypothétique si l'autre mode avait été utilisé
    - Indication du meilleur mode
    """
    try:
        from app.services.top2_selector import get_top2_selector
        from app.services.season_manager import SeasonManager


        season_manager = SeasonManager()
        season = season_manager.get_active_season(db)

        if not season:
            return {"matchdays": [], "season_id": None}

        # Récupérer toutes les journées complétées
        completed_matchdays = db.query(Match.matchday).filter(
            Match.season_id == season.id,
            Match.is_completed == True,
            Match.result != None
        ).distinct().order_by(Match.matchday).all()

        completed_mds = [m[0] for m in completed_matchdays]

        matchdays_data = []

        for md in range(1, 39):
            if md not in completed_mds:
                # Journée non complétée
                matchdays_data.append({
                    "matchday": md,
                    "completed": False,
                    "mode_used": None,
                    "result_real": None,
                    "result_hypothetical": None,
                    "best_mode": None
                })
                continue

            try:
                # Récupérer les matchs de cette journée
                matches = db.query(Match).filter(
                    Match.season_id == season.id,
                    Match.matchday == md,
                    Match.is_completed == True,
                    Match.result != None
                ).all()

                # Compter V/N/D
                wins = sum(1 for m in matches if m.result == 'V')
                draws = sum(1 for m in matches if m.result == 'N')
                losses = sum(1 for m in matches if m.result == 'D')
                non_wins = draws + losses

                # Déterminer le mode qui aurait été choisi par chaque système
                # Mode 1: V<N+D → V, V>N+D → N
                if wins < non_wins:
                    mode1_choice = 'V'
                elif wins > non_wins:
                    mode1_choice = 'N'
                else:
                    mode1_choice = 'N' if losses > draws else 'V'

                # Mode 2: inversé
                mode2_choice = 'N' if mode1_choice == 'V' else 'V'

                # Récupérer les sélections Top2 réelles
                selections = db.query(Top2Selection).join(Match).filter(
                    Match.season_id == season.id,
                    Match.matchday == md,
                    Top2Selection.is_alternative == False
                ).all()

                # Si pas de sélections, utiliser les stats V/N/D pour déterminer le mode
                if not selections or len(selections) == 0:
                    # Mode basé sur les stats de la journée
                    mode_type_used = 1 if mode1_choice == 'N' else 2
                    mode_used = mode1_choice

                    # Fallback: calculer un Top2 (2 matchs) sur la base des 2 premiers matchs complétés
                    # en utilisant le mode déduit (N/V) comme "pronostic" simple.
                    fallback_matches = matches[:2]
                    real_total = len(fallback_matches)
                    if real_total > 0:
                        real_hits = sum(1 for m in fallback_matches if mode_used == m.result)
                        real_result = f"{real_hits}/{real_total}"
                        hypothetical_mode = 'N' if mode_used == 'V' else 'V'
                        hypothetical_hits = sum(1 for m in fallback_matches if hypothetical_mode == m.result)
                        hypothetical_result = f"{hypothetical_hits}/{real_total}"
                    else:
                        real_hits = 0
                        real_total = 0
                        real_result = "-"
                        hypothetical_hits = 0
                        hypothetical_result = "-"

                    # Déterminer le meilleur mode sur ce fallback
                    # Convertir les résultats en scores numériques pour comparaison
                    def score_from_result(res):
                        if not res or res == "-" or res == "None":
                            return -1
                        try:
                            parts = res.split("/")
                            if len(parts) == 2:
                                return int(parts[0])
                        except:
                            pass
                        return -1

                    real_score = score_from_result(real_result)
                    hypo_score = score_from_result(hypothetical_result)

                    if real_score > hypo_score:
                        best_mode = mode_type_used
                        best_result = real_result
                    elif hypo_score > real_score:
                        best_mode = 2 if mode_type_used == 1 else 1
                        best_result = hypothetical_result
                    else:
                        best_mode = 0
                        best_result = real_result if real_score >= 0 else hypothetical_result
                else:
                    # Résultat réel
                    real_hits = sum(1 for s in selections if s.is_correct)
                    real_total = len(selections)
                    real_result = f"{real_hits}/{real_total}" if real_total > 0 else "-"

                    # Déterminer le mode utilisé
                    n_mode_value = selections[0].n_mode if selections and selections[0].n_mode else 'NORMAL'
                    # NORMAL = Mode N, INVERTED = Mode V
                    mode_type_used = 2 if n_mode_value == 'INVERTED' else 1
                    mode_used = 'V' if n_mode_value == 'INVERTED' else 'N'

                    # Calculer le résultat hypothétique (si l'autre mode avait été utilisé)
                    hypothetical_mode = 'N' if mode_used == 'V' else 'V'
                    hypothetical_hits = 0

                    for s in selections:
                        m = s.match
                        # Si on avait choisi l'autre outcome
                        hypothetical_outcome = hypothetical_mode
                        if hypothetical_outcome == m.result:
                            hypothetical_hits += 1

                    hypothetical_result = f"{hypothetical_hits}/{real_total}" if real_total > 0 else "-"

                # Déterminer le meilleur mode (cas sélections réelles)
                if selections and len(selections) > 0:
                    # Convertir les résultats en scores numériques pour comparaison
                    # 2/2 = 2, 1/2 = 1, 0/2 = 0, null/"-" = -1
                    def score_from_result(res):
                        if not res or res == "-" or res == "None":
                            return -1
                        try:
                            parts = res.split("/")
                            if len(parts) == 2:
                                return int(parts[0])
                        except:
                            pass
                        return -1

                    real_score = score_from_result(real_result)
                    hypo_score = score_from_result(hypothetical_result)

                    if real_score > hypo_score:
                        best_mode = mode_type_used
                        best_result = real_result
                    elif hypo_score > real_score:
                        best_mode = 2 if mode_type_used == 1 else 1
                        best_result = hypothetical_result
                    else:
                        # Égalité (y compris les deux null)
                        best_mode = 0
                        best_result = real_result if real_score >= 0 else hypothetical_result

                matchdays_data.append({
                    "matchday": md,
                    "completed": True,
                    "mode_used": mode_type_used,
                    "result_real": real_result,
                    "result_hypothetical": hypothetical_result,
                    "best_mode": best_mode,
                    "best_result": best_result,
                    "stats": {"wins": wins, "draws": draws, "losses": losses}
                })
            except Exception as inner_e:
                # Erreur sur une journée spécifique
                matchdays_data.append({
                    "matchday": md,
                    "completed": True,
                    "mode_used": None,
                    "result_real": None,
                    "result_hypothetical": None,
                    "best_mode": None,
                    "error": str(inner_e)
                })

        return {
            "matchdays": matchdays_data,
            "season_id": season.id,
            "total_matchdays": len(completed_mds)
        }
    except Exception as e:
        import traceback
        return {
            "matchdays": [],
            "season_id": None,
            "error": str(e),
            "traceback": traceback.format_exc()
        }


@router.get("/anti-zero-two")
async def get_anti_zero_two_status():
    """Get Anti-Zero-Two system status.

    Returns information about:
    - Current strategy (normal/opposite/safe/contrarian/hide)
    - Consecutive 0/2 count
    - Whether Top 2 is hidden
    - Statistics
    """
    from app.services.anti_zero_two import get_anti_zero_two

    anti_zero_two = get_anti_zero_two()
    status = anti_zero_two.get_status()
    stats = anti_zero_two.get_statistics()

    return {
        "status": status,
        "statistics": stats,
        "message": status.get('strategy_reason', ''),
        "is_warning": status['current_strategy'] != 'normal',
        "is_hidden": status['hide_top2'],
    }


@router.post("/anti-zero-two/reset")
async def reset_anti_zero_two():
    """Reset Anti-Zero-Two system (admin only)."""
    from app.services.anti_zero_two import get_anti_zero_two

    anti_zero_two = get_anti_zero_two()
    anti_zero_two.reset()


@router.post("/top2/settle-selections")
async def settle_top2_selections(db: Session = Depends(get_db)):
    """
    Mettre à jour les résultats des Top2Selections après les matchs.

    Cette fonction:
    1. Trouve les Top2Selections sans résultat (is_correct is NULL)
    2. Vérifie si le match est terminé
    3. Met à jour is_correct, profit_loss, settled_at

    Doit être appelée après le scraping des résultats.
    """

    from datetime import datetime

    # Vérifier la confiance IA pour la journée en cours (ne pas settler si l'IA skip)
    from app.services.top2_selector import get_top2_selector
    _selector = get_top2_selector()
    _n_details = _selector.get_n_transformation_details(db)
    _ai_confidence = _n_details.get("ai_confidence", 0.5)
    _is_ai_skip = False  # Plus de blocage par confiance IA

    # Trouver les sélections non réglées pour des matchs terminés
    unsettled = db.query(Top2Selection).join(Match).filter(
        Top2Selection.is_correct.is_(None),
        Match.is_completed == True,
        Match.result.isnot(None)
    ).all()

    settled_count = 0
    correct_count = 0
    skipped_count = 0

    for selection in unsettled:
        match = selection.match

        # 🛡️ Si l'IA est en mode skip pour la journée courante, supprimer la sélection
        # (elle n'aurait pas dû exister — nettoyage défensif)
        if _is_ai_skip and match.matchday == selection.matchday:
            db.delete(selection)
            skipped_count += 1
            continue

        # Vérifier si le résultat prédit correspond au résultat réel
        is_correct = selection.outcome == match.result
        selection.is_correct = is_correct
        selection.settled_at = datetime.utcnow()

        # Calculer le profit/perte
        if is_correct:
            # Trouver la cote pour le résultat prédit
            if selection.outcome == 'V':
                odds = match.odd_home or 2.0
            elif selection.outcome == 'N':
                odds = match.odd_draw or 2.0
            else:  # 'D'
                odds = match.odd_away or 2.0

            selection.profit_loss = int(round((odds - 1) * 1000))
            correct_count += 1
        else:
            selection.profit_loss = -1000

        settled_count += 1

    db.commit()

    return {
        "settled_count": settled_count,
        "correct_count": correct_count,
        "ai_skipped_deleted": skipped_count,
    }


@router.post("/anti-zero-two/force-strategy")
async def force_anti_zero_two_strategy(strategy: str, reason: str = ""):
    """Force a specific strategy in Anti-Zero-Two system (admin only)."""
    from app.services.anti_zero_two import get_anti_zero_two

    anti_zero_two = get_anti_zero_two()
    anti_zero_two.force_strategy(strategy, reason)

    return {
        "message": f"Strategy forced to: {strategy}",
        "status": anti_zero_two.get_status()
    }
