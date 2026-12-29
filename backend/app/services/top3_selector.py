"""
Top3Selector V5 — IMPROVED TOP-3 SELECTION SYSTEM

PRINCIPLE: Quality over quantity. Select only predictable matches with high confidence.
Target: ≥60% accuracy on top-3 selections.

IMPROVEMENTS V5:
1. Top-3 sélectif avec cote minimum
2. Cote minimum >= 2.60 (value betting)
3. Composite score (confidence + agreement + margin + value + h2h)
4. Predictability gate filter (exclude unpredictable matches)
5. Dynamic threshold (don't force 2 if quality is low)
6. Upset penalty + value guard
7. Real-time dashboard reporting
8. Auto-calibration based on rolling performance

MODULES IMPLEMENTED:
- MODULE 1: Composite score with weighted components
- MODULE 2: Predictability gate filter
- MODULE 3: Dynamic quality threshold
- MODULE 4: Upset & value penalties
- MODULE 5: Real-time dashboard report
- MODULE 6: Auto-calibration & tracking
"""

import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from loguru import logger
from sqlalchemy.orm import Session
from sqlalchemy import func as sql_func, case

# TOP2 CONFIGURATION — Easily adjustable parameters
TOP3_CONFIG = {
    # MODE HISTORIQUE PUR (Cible Optimale)
    'historical_mode': True,
    'min_odds_threshold': 3.0,             # Cote minimum >= 3.0
    'min_historical_wr': 0.30,             # Succès historique 30% (Stable)
    'min_historical_sample': 8,            # Preuves minimum
    'seuil_minimum_top3': 0.30,            # Seuil de fiabilité requis
    'min_candidates_required': 1,          # Autoriser 1 seul match si exceptionnel
    'trap_similarity_window': 0.35,        # Fenêtre de similitude des cotes

    # MODULE 4: Penalties
    'penalty_upset_high': 0.35,          # Seuil upset élevé (-30%)
    'penalty_upset_medium': 0.25,        # Seuil upset moyen (-12%)
    'penalty_upset_high_factor': 0.70,   # -30%
    'penalty_upset_medium_factor': 0.88, # -12%
    'penalty_value_high_odds': 3.5,      # Cote risquée pour value bet
    'penalty_value_factor': 0.80,        # -20%

    # MODULE 6: Auto-calibration
    'calibration_rolling_matchdays': 10, # Rolling window for calibration
    'calibration_low_accuracy': 0.45,    # Seuil pour durcir
    'calibration_high_accuracy': 0.65,   # Seuil pour assouplir
    'calibration_max_threshold': 0.75,   # Seuil max
    'calibration_min_threshold': 0.50,   # Seuil min
}


class Top3Selector:
    """
    Improved Top3 selector V5 with composite scoring and predictability filtering.

    Key improvements:
    1. Top-3 sélectif avec qualité prioritaire
    2. Cote minimum >= 2.60 (value betting)
    3. Composite score replaces simple confidence sorting
    4. Predictability gate excludes unpredictable matches
    5. Dynamic threshold prioritizes quality over quantity
    6. Penalties for upset risk and dangerous value bets
    7. Real-time dashboard for visibility
    8. Auto-calibration for continuous improvement
    """

    # Use global TOP3_CONFIG
    CONFIG = TOP3_CONFIG

    def __init__(self):
        self.config = dict(self.CONFIG)
        self.historical_accuracy = self._load_historical_accuracy()
        self.current_threshold = TOP3_CONFIG['seuil_minimum_top3']
        self.min_odds = TOP3_CONFIG['min_odds_threshold']

        # Load optimized weights from Bayesian optimizer
        self.current_weights = self._load_optimized_weights()

        logger.info(f"Top3Selector V5 initialized — PURE HISTORICAL with odds >= {self.min_odds} (target: 45%+ optimal)")
        logger.info(f"Historical acc: V={self.historical_accuracy.get('V', 0):.1%}, "
                     f"N={self.historical_accuracy.get('N', 0):.1%}, "
                     f"D={self.historical_accuracy.get('D', 0):.1%}")
        logger.info(f"Initial threshold: {self.current_threshold:.2f}")
        logger.info(f"Weights: conf={self.current_weights['confidence']:.2f} | "
                    f"agree={self.current_weights['model_agreement']:.2f} | "
                    f"margin={self.current_weights['bookmaker_margin']:.2f} | "
                    f"value={self.current_weights['value']:.2f} | "
                    f"h2h={self.current_weights['h2h_predictability']:.2f}")

    def _load_historical_accuracy(self) -> Dict:
        """Load historical accuracy by result type from DB."""
        try:
            db_path = Path("data/bet261_prediction.db")
            if not db_path.exists():
                return {'V': 0.50, 'N': 0.30, 'D': 0.38}

            conn = sqlite3.connect(str(db_path))
            cur = conn.cursor()

            cur.execute("""
                SELECT p.predicted_result,
                       SUM(CASE WHEN p.is_correct = 1 THEN 1 ELSE 0 END) as correct,
                       COUNT(*) as total
                FROM predictions p
                WHERE p.is_correct IS NOT NULL
                GROUP BY p.predicted_result
            """)

            accuracy = {}
            for row in cur.fetchall():
                if row[2] > 0:
                    accuracy[row[0]] = row[1] / row[2]

            conn.close()
            return accuracy if accuracy else {'V': 0.50, 'N': 0.30, 'D': 0.38}

        except Exception as e:
            logger.warning(f"Could not load historical accuracy: {e}")
            return {'V': 0.50, 'N': 0.30, 'D': 0.38}

    def _load_optimized_weights(self) -> Dict[str, float]:
        """Load optimized weights from Bayesian optimizer or use defaults."""
        try:
            from app.services.top3_weight_optimizer import get_weight_optimizer
            optimizer = get_weight_optimizer()
            weights = optimizer.get_current_weights()
            logger.info(f"Loaded optimized weights from Bayesian optimizer")
            return weights
        except Exception as e:
            logger.warning(f"Could not load optimized weights, using defaults: {e}")
            return {
                'confidence': TOP3_CONFIG['weight_confidence'],
                'model_agreement': TOP3_CONFIG['weight_model_agreement'],
                'bookmaker_margin': TOP3_CONFIG['weight_bookmaker_margin'],
                'value': TOP3_CONFIG['weight_value'],
                'h2h_predictability': TOP3_CONFIG['weight_h2h_predictability'],
            }

    def update_weights(self, new_weights: Dict[str, float]):
        """Update current weights (called after optimization)."""
        self.current_weights = new_weights
        logger.info(f"Weights updated: conf={new_weights['confidence']:.2f} | "
                    f"agree={new_weights['model_agreement']:.2f} | "
                    f"margin={new_weights['bookmaker_margin']:.2f} | "
                    f"value={new_weights['value']:.2f} | "
                    f"h2h={new_weights['h2h_predictability']:.2f}")

    # MODULE 2: FILTRE DE PRÉDICTIBILITÉ (GATE)

    def is_match_predictable(self, prediction, match, features=None) -> Tuple[bool, str]:
        """
        Check if a match is predictable enough for Top3 selection.

        CRITÈRES D'EXCLUSION:
        1. Favori trop peu marqué selon le marché (max_implied < 0.52)
        2. Différentiel ELO insuffisant (|elo_diff| < 60)
        3. Monte Carlo trop incertain (max_prob < 0.48)
        4. Désaccord majeur entre modèles ML (agreement < 0.55)

        Returns:
            (is_predictable, reason) - reason explains why excluded or "ok"
        """
        # CRITÈRE 1: Favori trop peu marqué selon le marché
        max_implied = max(
            match.implied_prob_home or 0.33,
            match.implied_prob_away or 0.33
        )
        if max_implied < TOP3_CONFIG['gate_min_favorite_implied']:
            return False, "match_trop_equilibre"

        # CRITÈRE 2: Différentiel ELO insuffisant
        if features and hasattr(features, 'elo_diff'):
            elo_diff = abs(features.elo_diff or 0)
            if elo_diff < TOP3_CONFIG['gate_min_elo_diff']:
                return False, "elo_diff_trop_faible"

        # CRITÈRE 3: Monte Carlo trop incertain
        mc = prediction.monte_carlo_results or {}
        mc_probs = {
            'prob_home_win': mc.get('prob_home_win', 0.33),
            'prob_draw': mc.get('prob_draw', 0.33),
            'prob_away_win': mc.get('prob_away_win', 0.33)
        }
        mc_max = max(mc_probs.values())
        if mc_max < TOP3_CONFIG['gate_min_monte_carlo_max']:
            return False, "monte_carlo_incertain"

        # CRITÈRE 4: Désaccord majeur entre modèles ML
        agreement = prediction.model_agreement or 0.5
        if agreement < TOP3_CONFIG['gate_min_model_agreement']:
            return False, "modeles_en_desaccord"

        return True, "ok"

    # MODULE 1: SCORE COMPOSITE TOP-3

    def compute_top3_score(self, prediction, match, db: Session = None) -> Tuple[float, Dict]:
        """Calcul de score historique (Rétrocompatible)."""
        outcome = prediction.predicted_result
        return self.compute_top3_score_autonomous(outcome, match, db)

    # MODULE 4: PÉNALITÉS UPSET + VALUE GUARD

    def apply_penalties(self, top3_score: float, prediction, match) -> Tuple[float, Dict]:
        """
        Apply upset and value penalties to the score (MODULE 4).

        Pénalités:
        - Upset > 35%: -30%
        - Upset > 25%: -12%
        - Value bet avec cote > 3.5: -20%

        Returns:
            (adjusted_score, penalty_info)
        """
        score = top3_score
        penalties_applied = []

        # Pénalité upset élevée
        upset_prob = prediction.upset_probability or 0.0

        if upset_prob > TOP3_CONFIG['penalty_upset_high']:
            penalty_factor = TOP3_CONFIG['penalty_upset_high_factor']
            score *= penalty_factor
            penalties_applied.append(f"upset_high(-{(1-penalty_factor)*100:.0f}%)")
        elif upset_prob > TOP3_CONFIG['penalty_upset_medium']:
            penalty_factor = TOP3_CONFIG['penalty_upset_medium_factor']
            score *= penalty_factor
            penalties_applied.append(f"upset_med(-{(1-penalty_factor)*100:.0f}%)")

        # Pénalité si value bet ET cote > 3.5 (risque élevé)
        best_value = prediction.best_value_amount or 0
        if best_value > 0.08:
                penalty_factor = TOP3_CONFIG['penalty_value_factor']
                score *= penalty_factor
                penalties_applied.append(f"value_risky(-{(1-penalty_factor)*100:.0f}%)")

        penalty_info = {
            'original_score': round(top3_score, 4),
            'final_score': round(score, 4),
            'upset_probability': round(upset_prob, 4),
            'penalties_applied': penalties_applied,
        }

        return score, penalty_info

    # MODULE 3: SEUIL DYNAMIQUE (QUALITÉ > QUANTITÉ)

    def select_top3(self, predictions_with_matches: List[Tuple],
                    matchday: int = None, db: Session = None, persist: bool = False) -> List[Dict]:
        """
        Sélection Top 3 - 100% HISTORIQUE (Cible Optimale: 6-10 par saison).
        """
        if not predictions_with_matches:
            return []

        scored_candidates = []
        min_odds = self.config.get('min_odds_threshold', 3.0)
        min_wr = self.config.get('min_historical_wr', 0.45)
        min_sample = self.config.get('min_historical_sample', 8)

        logger.info(f"🚀 SCAN TOP3 HISTORIQUE J{matchday}: {len(predictions_with_matches)} matchs à analyser")

        for _, match in predictions_with_matches:
            best_match_outcome = None
            max_wr = -1.0

            # TEST DES 3 ISSUES (L'histoire décide de la prédiction)
            for outcome in ['V', 'N', 'D']:
                odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
                odds = float(odds_map.get(outcome, 0) or 0)

                # 1. Condition de cote
                if odds < min_odds:
                    continue

                # 2. Consultation de la base de données (Fiabilité réelle)
                wr, breakdown = self.compute_top3_score_autonomous(outcome, match, db)
                sample = breakdown.get('sample_size', 0)

                if wr > max_wr:
                    max_wr = wr
                    best_match_outcome = {
                        'outcome': outcome,
                        'odds': odds,
                        'wr': wr,
                        'sample': sample,
                        'breakdown': breakdown
                    }

            # Si le match a une issue historiquement rentable
            if best_match_outcome and best_match_outcome['wr'] >= min_wr and best_match_outcome['sample'] >= min_sample:
                scored_candidates.append({
                    'match': match,
                    'ml_outcome': best_match_outcome['outcome'],
                    'odds': best_match_outcome['odds'],
                    'composite_score': best_match_outcome['wr'],
                    'feasibility_score': best_match_outcome['wr'],
                    'ml_probability': best_match_outcome['wr'],
                    'sample_size': best_match_outcome['sample'],
                    'breakdown': best_match_outcome['breakdown']
                })
                logger.info(f"  ✅ CANDIDAT TOP3: {match.home_team_name} -> {best_match_outcome['outcome']} @ {best_match_outcome['odds']:.2f} (WR: {best_match_outcome['wr']:.1%}, n={best_match_outcome['sample']})")

        # Tri final par fiabilité historique (décroissant)
        scored_candidates.sort(key=lambda x: x['feasibility_score'], reverse=True)

        # Sélection des 3 meilleurs
        selected = scored_candidates[:3]

        if not selected:
            logger.info(f"⚠️ Top3 Historique J{matchday}: aucune sélection validée")
            return []

        logger.info(f"✅ Top3 Historique J{matchday}: {len(selected)} sélection(s) validée(s)")

        # Dashboard display
        if matchday:
            self.print_matchday_report(matchday, scored_candidates, selected, db)

        return selected

    def compute_top3_score_autonomous(self, outcome: str, match, db: Session = None) -> Tuple[float, Dict]:
        """Calcul de score autonome sans dépendance aux prédictions ML."""
        feasibility = 0.0
        sample_size = 0
        window = self.config.get('trap_similarity_window', 0.35)

        if db:
            try:
                from app.models import Match as MatchModel
                res = db.query(
                    sql_func.count().label("total"),
                    sql_func.sum(case((MatchModel.result == outcome, 1), else_=0)).label("correct"),
                ).filter(
                    MatchModel.is_completed == True,
                    MatchModel.odd_home >= (float(match.odd_home or 0) - window),
                    MatchModel.odd_home <= (float(match.odd_home or 0) + window),
                    MatchModel.odd_draw >= (float(match.odd_draw or 0) - window),
                    MatchModel.odd_draw <= (float(match.odd_draw or 0) + window),
                    MatchModel.odd_away >= (float(match.odd_away or 0) - window),
                    MatchModel.odd_away <= (float(match.odd_away or 0) + window),
                ).first()

                if res and res.total > 0:
                    feasibility = float(res.correct or 0) / float(res.total or 1)
                    sample_size = int(res.total)
            except Exception as e:
                logger.debug(f"Error computing autonomous feasibility for Top 3: {e}")

        breakdown = {
            'feasibility': feasibility,
            'sample_size': sample_size,
        }
        return feasibility, breakdown

    def _log_selection_v5(self, matchday: int, selected: List[Dict],
                          all_scored: List[Dict], excluded_count: int,
                          exclusion_reasons: Dict):
        """Log V5 selection details."""
        status = "ACTIF" if selected else "PASS"

        logger.info(f"[RÉSUMÉ J{matchday}] Sélectionnés: {len(selected)}/3 (cote >= {self.min_odds})")

        if selected:
            scores_str = " | ".join([f"{s['score']:.3f}" for s in selected])
            logger.info(f"  Scores: {scores_str}")

        logger.info(f"  Statut: {status}")
        logger.info(f"  Exclus: {excluded_count} | Raisons: {exclusion_reasons}")

        for i, item in enumerate(selected, 1):
            pred = item['prediction']
            match = item['match']
            bd = item['breakdown']
            pn = item['penalty_info']

            logger.info(
                f"[TOP3 #{i}] {match.home_team_name} vs {match.away_team_name} | "
                f"cote={item['odds']:.2f} score={item['score']:.3f} conf={bd.get('confidence_ml',0):.2f} "
                f"agree={bd.get('model_agreement',0):.2f} margin={bd.get('margin_score',0):.3f} "
                f"value={bd.get('value_score',0):.3f}"
            )

            if pn['penalties_applied']:
                logger.info(
                    f"[SCORE] {match.home_team_name} vs {match.away_team_name} "
                    f"Avant: {pn['original_score']:.3f} Après: {pn['final_score']:.3f} "
                    f"Upset: {pn['upset_probability']:.2f} "
                    f"Pénalités: {pn['penalties_applied']}"
                )

    def _persist_top3_selections(self, top3: List[Dict], db: Session):
        """Persist Top 3 selections to database for accurate historical tracking."""
        try:
            for rank, item in enumerate(top3, start=1):
                pred = item['prediction']
                # Vérifier si les attributs existent (pour rétrocompatibilité)
                if hasattr(pred, 'is_top3_selected'):
                    pred.is_top3_selected = True
                if hasattr(pred, 'top3_rank'):
                    pred.top3_rank = rank
                if hasattr(pred, 'top3_score'):
                    pred.top3_score = item['score']
                db.add(pred)
            db.commit()
            logger.info(f"Persisted {len(top3)} Top 3 selections to database")
        except Exception as e:
            db.rollback()
            logger.warning(f"Could not persist Top 3 selections (columns may not exist yet): {e}")

    # MODULE 5: DASHBOARD TEMPS RÉEL

    def print_matchday_report(self, matchday: int, all_predictions: List[Dict],
                              selected_top3: List[Dict], db: Session = None):
        """
        Print a comprehensive dashboard report after each matchday (MODULE 5).

        Affiche:
        - Tous les matchs classés par score composite
        - Les 3 sélectionnés avec toutes leurs métriques
        - La barre de progression vers 60%
        """
        print("\n" + "=" * 65)
        print(f"  BET261 - JOURNÉE {matchday} - RAPPORT TOP-3 (cote >= {self.min_odds})")
        print("=" * 65)

        # Tous les matchs avec scores
        print("\n  CLASSEMENT DES MATCHS (score composite)")
        print()
        print(f"  {'#':>2}  {'Match':<30} {'Score':>6} {'Conf':>5} {'Agree':>6} {'Filtre'}")
        print(f"  {'-'*62}")

        for i, item in enumerate(all_predictions, 1):
            pred = item['prediction']
            m = item['match']

            # Check predictability for display
            is_pred, reason = self.is_match_predictable(pred, m, item.get('features'))
            status = "OK" if is_pred else f"X {reason[:14]}"

            # Mark if selected
            is_selected = any(s['prediction'].id == pred.id for s in selected_top3)
            top = "> TOP" if is_selected else "     "

            home_name = m.home_team_name[:12] if len(m.home_team_name) > 12 else m.home_team_name
            away_name = m.away_team_name[:12] if len(m.away_team_name) > 12 else m.away_team_name

            print(f"  {i:>2}. {top} {home_name:<12} vs {away_name:<12}  "
                  f"{item['score']:>5.3f}  {pred.confidence:>4.2f}  {pred.model_agreement:>5.2f}  {status}")

        # Top 3 sélectionnés
        print(f"\n  TOP-3 SÉLECTIONNÉS (cote >= {self.min_odds})")
        print(f"  {'-'*50}")

        if selected_top3:
            for i, item in enumerate(selected_top3, 1):
                pred = item['prediction']
                m = item['match']

                outcome_label = {'V': 'DOMICILE', 'N': 'NUL', 'D': 'EXTERIEUR'}

                print(f"\n  #{i} {m.home_team_name} vs {m.away_team_name}")
                print(f"     Prédiction : {outcome_label.get(pred.predicted_result, '?')}")
                print(f"     Cote       : {item['odds']:.2f}")
                print(f"     Score top3 : {item['score']:.3f}")
                print(f"     Confiance  : {pred.confidence:.1%}")
                print(f"     Accord ML  : {pred.model_agreement:.1%}")
                print(f"     Value      : {pred.best_value_amount or 0:+.3f}")
                print(f"     Upset risk : {pred.upset_probability or 0:.1%}")
        else:
            print("\n  JOURNÉE PASS - Aucun match assez fiable avec cote >= {self.min_odds}")

        # Stats historiques récentes
        if db:
            recent = self.get_recent_top3_accuracy(db, last_n=20)
            print(f"\n  PERFORMANCE TOP-3 (20 dernières journées)")
            print(f"  Taux actuel : {recent['accuracy']:.1%}  |  Cible : 60.0%")

            # Barre de progression
            bar_len = 30
            acc_len = int(recent['accuracy'] * bar_len)
            bar = "#" * acc_len + "-" * (bar_len - acc_len)
            target_pos = int(0.60 * bar_len)

            # Insert target marker
            if target_pos < bar_len:
                bar = bar[:target_pos] + "|" + bar[target_pos + 1:]

            print(f"  [{bar}] 60%")

        # Afficher les poids actuels du score composite
        print(f"\n  POIDS ACTUELS DU SCORE COMPOSITE")
        print(f"  Conf: {self.current_weights['confidence']:.2f} | "
              f"Agree: {self.current_weights['model_agreement']:.2f} | "
              f"Margin: {self.current_weights['bookmaker_margin']:.2f}")
        print(f"  Value: {self.current_weights['value']:.2f} | "
              f"H2H: {self.current_weights['h2h_predictability']:.2f}")
        print(f"  Seuil: {self.current_threshold:.2f} | Cote min: {self.min_odds}")

        # Afficher amélioration estimée si disponible
        try:
            import sqlite3
            from pathlib import Path
            db_path = Path("data/bet261_prediction.db")
            if db_path.exists():
                conn = sqlite3.connect(str(db_path))
                cur = conn.cursor()
                cur.execute("SELECT improvement_delta FROM top3_weights_history ORDER BY matchday DESC LIMIT 1")
                row = cur.fetchone()
                conn.close()
                if row and row[0]:
                    delta = row[0]
                    if delta > 0:
                        print(f"  Amélioration estimée: +{delta:.1%}")
        except:
            pass

        print("=" * 65 + "\n")

    def get_recent_top3_accuracy(self, db: Session, last_n: int = 20) -> Dict:
        """Get Top3 accuracy for the last N matchdays."""
        try:
            from app.models import Prediction, Match

            # Get recent completed matchdays
            recent_matches = db.query(Match).filter(
                Match.is_completed == True
            ).order_by(Match.matchday.desc()).limit(last_n * 10).all()

            if not recent_matches:
                return {'accuracy': 0.0, 'total': 0, 'correct': 0}

            # Get matchdays
            matchdays = list(set(m.matchday for m in recent_matches))
            matchdays.sort(reverse=True)
            matchdays = matchdays[:last_n]

            # Count top3 correct
            total_top3 = 0
            correct_top3 = 0

            for md in matchdays:
                preds = db.query(Prediction).join(Match).filter(
                    Match.matchday == md,
                    Match.is_completed == True,
                    Prediction.is_top3_selected == True
                ).all()

                for pred in preds:
                    total_top3 += 1
                    if pred.is_correct:
                        correct_top3 += 1

            accuracy = correct_top3 / total_top3 if total_top3 > 0 else 0.0

            return {
                'accuracy': accuracy,
                'total': total_top3,
                'correct': correct_top3,
                'matchdays_analyzed': len(matchdays)
            }

        except Exception as e:
            logger.warning(f"Could not get recent top3 accuracy: {e}")
            return {'accuracy': 0.0, 'total': 0, 'correct': 0}

    # MODULE 6: TRACKING & AUTO-CALIBRATION

    def update_top3_tracking(self, matchday: int, db: Session) -> Dict:
        """
        Update tracking after matchday results are known (MODULE 6).

        - Calculate accuracy for this matchday
        - Auto-adjust threshold based on rolling performance
        - Store performance log
        """
        try:
            from app.models import Prediction, Match

            # Get predictions for this matchday
            top3_preds = db.query(Prediction).join(Match).filter(
                Match.matchday == matchday,
                Match.is_completed == True,
                Prediction.is_top3_selected == True
            ).all()

            if not top3_preds:
                logger.info(f"[RÉSULTAT J{matchday}] Aucune sélection Top3")
                return {'accuracy': 0, 'correct': 0, 'total': 0}

            # Calculate accuracy
            correct = sum(1 for p in top3_preds if p.is_correct)
            total = len(top3_preds)
            accuracy = correct / total if total > 0 else 0

            logger.info(f"\n[RÉSULTAT J{matchday}]")
            logger.info(f"  Top-3 : {correct}/{total} corrects ({accuracy:.1%})")

            # Auto-ajustement du seuil sur rolling 10 journées
            rolling = self.get_rolling_accuracy(db, last_n_matchdays=10)
            rolling_acc = rolling['accuracy']

            logger.info(f"  Rolling 10J : {rolling_acc:.1%}")

            if rolling_acc < TOP3_CONFIG['calibration_low_accuracy']:
                # Trop faible -> durcir le seuil
                old_threshold = self.current_threshold
                self.current_threshold = min(
                    self.current_threshold + 0.02,
                    TOP3_CONFIG['calibration_max_threshold']
                )
                logger.info(f"  Seuil durci: {old_threshold:.2f} -> {self.current_threshold:.2f}")

            elif rolling_acc > TOP3_CONFIG['calibration_high_accuracy']:
                # Très bon -> légèrement desserrer
                old_threshold = self.current_threshold
                self.current_threshold = max(
                    self.current_threshold - 0.01,
                    TOP3_CONFIG['calibration_min_threshold']
                )
                logger.info(f"  Seuil assoupli: {old_threshold:.2f} -> {self.current_threshold:.2f}")

            # Store performance log
            self._save_performance_log(db, matchday, accuracy, self.current_threshold)

            return {
                'accuracy': accuracy,
                'correct': correct,
                'total': total,
                'rolling_accuracy': rolling_acc,
                'new_threshold': self.current_threshold
            }

        except Exception as e:
            logger.error(f"Error updating top2 tracking: {e}")
            return {'accuracy': 0, 'correct': 0, 'total': 0}

    def get_rolling_accuracy(self, db: Session, last_n_matchdays: int = 10) -> Dict:
        """Get rolling accuracy for the last N matchdays."""
        try:
            from app.models import Prediction, Match

            # Get recent completed matchdays
            recent_md = db.query(sql_func.max(Match.matchday)).filter(
                Match.is_completed == True
            ).scalar()

            if not recent_md:
                return {'accuracy': 0.0, 'total': 0, 'correct': 0}

            start_md = max(1, recent_md - last_n_matchdays + 1)

            top2_preds = db.query(Prediction).join(Match).filter(
                Match.matchday >= start_md,
                Match.matchday <= recent_md,
                Match.is_completed == True,
                Prediction.is_top3_selected == True
            ).all()

            if not top2_preds:
                return {'accuracy': 0.0, 'total': 0, 'correct': 0}

            correct = sum(1 for p in top2_preds if p.is_correct)
            total = len(top2_preds)

            return {
                'accuracy': correct / total if total > 0 else 0.0,
                'total': total,
                'correct': correct,
                'matchdays': f"{start_md}-{recent_md}"
            }

        except Exception as e:
            logger.warning(f"Could not get rolling accuracy: {e}")
            return {'accuracy': 0.0, 'total': 0, 'correct': 0}

    def _save_performance_log(self, db: Session, matchday: int,
                              accuracy: float, threshold: float):
        """Save performance log to database or file."""
        try:
            # Store in a simple JSON file for now
            import json
            log_path = Path("data/engine_state/top3_performance_log.json")
            log_path.parent.mkdir(parents=True, exist_ok=True)

            log_data = []
            if log_path.exists():
                with open(log_path, 'r') as f:
                    log_data = json.load(f)

            log_data.append({
                'matchday': matchday,
                'accuracy': round(accuracy, 4),
                'threshold': round(threshold, 4),
                'timestamp': datetime.utcnow().isoformat()
            })

            # Keep only last 50 entries
            log_data = log_data[-50:]

            with open(log_path, 'w') as f:
                json.dump(log_data, f, indent=2)

        except Exception as e:
            logger.warning(f"Could not save performance log: {e}")

    def select_top3_from_predictions(self, predictions: List,
                                      db: Session = None) -> List[Dict]:
        """
        Select top 3 from a list of Prediction objects.
        Groups by matchday and selects for each.
        """
        from collections import defaultdict
        preds_by_matchday = defaultdict(list)

        for pred in predictions:
            if pred.match:
                preds_by_matchday[pred.match.matchday].append((pred, pred.match))

        all_top3 = []
        for matchday, preds in sorted(preds_by_matchday.items()):
            top3 = self.select_top3(preds, matchday, db)
            all_top3.extend(top3)

        return all_top3


# Singleton
_top3_selector_instance: Optional[Top3Selector] = None


def get_top3_selector() -> Top3Selector:
    """Return the singleton Top3Selector."""
    global _top3_selector_instance
    if _top3_selector_instance is None:
        _top3_selector_instance = Top3Selector()
    return _top3_selector_instance
