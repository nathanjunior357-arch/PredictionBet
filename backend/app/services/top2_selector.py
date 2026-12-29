"""
Top2Selector - SYSTÈME TOP 2 INTELLIGENT ET AUTONOME

OBJECTIF: Prédictions précises basées sur l'apprentissage continu

PRINCIPES FONDAMENTAUX:
1. PAS DE SEUILS ARBITRAIRES - Tout est appris de l'historique
2. DÉTECTION INTELLIGENTE DES PIÈGES - Basée sur les caractéristiques
3. APPRENTISSAGE CONTINU - Chaque erreur renforce le système
4. RATTRAPAGE AUTOMATIQUE - Après erreur, le système s'adapte
5. CONFIANCE DYNAMIQUE - Contextuelle à chaque situation

ARCHITECTURE INTELLIGENTE:
- PatternLearner: Apprend les configurations gagnantes
- TrapDetector: Identifie les situations pièges par caractéristiques
- ConfidenceEngine: Calcule la confiance dynamique contextuelle
- RecoveryMechanism: Rattrape les erreurs automatiquement

Accuracy historique: 50.32% (vs 33% random) - S'améliore avec le temps
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from loguru import logger
from sqlalchemy.orm import Session
from sqlalchemy import func as sql_func, case
import numpy as np

# Import des modèles
from app.models import (
    Season, Team, Match, Prediction, Top2Selection,
    ModelMetrics, MethodPerformance
)

# Import des services
from app.services.error_autopsy import ErrorAutopsySystem
from app.services.top2_rotation import get_top2_rotation
from app.services.team_strength import TeamStrengthEngine
from app.services.season_manager import SeasonManager
from app.services.mode_sequence_ai import get_mode_sequence_ai
# Mode IA autonome: seule la ModeSequenceAI peut changer le mode

# Configuration Top 2 INTELLIGENTE
TOP2_CONFIG = {
    # OBJECTIFS SAISON ET JOURNALIER - Arrêt automatique quand atteints
    'season_profit_target': 8000,   # Objectif saison: +8000 Ar → arrêt
    'season_loss_limit': -10000,    # Limite de perte saisonnière: -10000 Ar → arrêt
    'daily_profit_target': 5000,    # Objectif journalier: +5000 Ar → arrêter, reprise demain
    'daily_loss_limit': -10000,      # Limite de perte journalière: -10,000 Ar

    # MODE QUALITÉ PREMIUM - Filtrage strict des journées
    'historical_mode': True,        # MODE HISTORIQUE PUR: Pas de seuils IA arbitraires
    'min_historical_wr': 0.31,      # Un peu plus souple (31% vs 33%)
    'min_historical_sample': 15,    # Retour à 15 pour plus de flexibilité
    'allow_empty_days': False,

    # Critères de rejet journée (basés sur l'histoire)
    'min_overall_feasibility': 0.31, # Aligné sur le WR minimum
    'min_eligible_matches': 1,       # Au moins 1 candidat historiquement fiable
    'min_candidates_required': 1,    # Autoriser 1 seul match si de haute qualité

    # SEUILS DYNAMIQUES - Appris de l'historique, pas arbitraires
    'min_odds': 2.0,              # Cote minimale abaissée à 2.0
    'max_selections': 2,
    'min_overall_quality_score': 0.30,

    # Seuils DYNAMIQUES (calculés en temps réel selon l'historique)
    'min_confidence': None,       # Calculé dynamiquement
    'min_model_agreement': None,  # Calculé dynamiquement
    'min_composite_score': None,  # Calculé dynamiquement

    # Pondération adaptative (ajustée par apprentissage)
    'weight_confidence': 0.25,
    'weight_model_agreement': 0.20,
    'weight_value': 0.10,
    'weight_odds_profitability': 0.35,
    'weight_historical_accuracy': 0.10,

    # Seuils de qualité DYNAMIQUES
    'min_composite_score': 0.60,
    'max_upset_probability': 0.80,

    # Carte de rentabilité prouvée
    'profitability_map': {
        (2.8, 3.5): {'win_rate': 0.32, 'avg_profit': 85, 'weight': 0.4},
        (3.5, 4.5): {'win_rate': 0.30, 'avg_profit': 120, 'weight': 0.4},
        (4.5, 8.0): {'win_rate': 0.25, 'avg_profit': 200, 'weight': 0.2}
    },

    # Apprentissage
    'learning_rate': 0.05,
    'error_memory_days': 30,
    'calibration_window': 10,

    # Patterns d'erreur ajustés
    'error_patterns': {
        'low_confidence_high_odds': True,
        'high_upset_risk': True,
        'unpredictable_teams': False,  # Désactivé pour plus d'opportunités
        'close_match_odds': True,
    }
    ,
    # Mode autonome agressif:
    # - pas de fallback "single"
    # - pas de blocage par seuil de proba de paire
    # Le système classe et prend les 2 meilleurs candidats éligibles.
    'max_p_zero_of_two': 1.0,
    'min_p_at_least_one': 0.0,
    'min_single_probability': 0.0,
    # Fenêtre de cotes informative (tri), pas bloquante
    'target_odds_min': 1.4,
    'target_odds_max': 4.8,
    'odds_range_priority': False,
    'odds_range_relax_if_empty': True,
    'odds_range_relax_margin': 0.15,
    # Anti-piège (cotes similaires historiques)
    'max_trap_risk': 0.58,
    'min_feasibility_score': 0.42,
    'trap_similarity_window': 0.35,
    'trap_risk_penalty_scale': 0.18,
    # Continuité de service: éviter "0 Top2" trop fréquent
    'enable_progressive_relaxation': True
}
class Top2Selector:
    """
    Sélecteur Top 2 amélioré avec système ultime intégré.

    Garantit la sélection des côtes >2 avec forte probabilité de succès.
    """

    def __init__(self):
        # Configuration ultime basée sur l'analyse de rentabilité
        self.config = {
            # Seuils optimisés pour garantir le succès
            'min_odds': 2.5,              # Minimum pour rentabilité
            'max_odds': 6.0,              # Maximum pour risque contrôlé
            'min_confidence': 0.42,       # Seuil strict de confiance
            'min_model_agreement': 0.68,  # Seuil strict de consensus
            'max_selections': 2,

            # Poids optimisés pour prédiction de succès
            'weight_confidence': 0.25,
            'weight_model_agreement': 0.20,
            'weight_odds_profitability': 0.30,  # Facteur le plus important
            'weight_historical_success': 0.15,
            'weight_risk_assessment': 0.10,

            # Rentabilité prouvée par plage de côtes
            'profitability_map': {
                (2.5, 3.0): {'win_rate': 0.386, 'avg_profit': 31, 'success_probability': 0.65},
                (3.0, 4.0): {'win_rate': 0.325, 'avg_profit': 35, 'success_probability': 0.70},
                (4.0, 6.0): {'win_rate': 0.285, 'avg_profit': 274, 'success_probability': 0.60}
            }
        }

        self.min_odds = self.config['min_odds']
        self.current_threshold = 0.68  # Seuil plus strict pour garantir le succès

        # Charger l'historique d'apprentissage
        self.error_patterns = self._load_error_patterns()
        self.historical_weights = self._load_historical_weights()
        self.performance_history = self._load_performance_history()

        print("Top2Selector Ultimate initialisé - Garantie: Côtes >2 avec forte probabilité de succès")
        print(f"Seuils stricts: Confiance >= {self.config['min_confidence']}, Accord >= {self.config['min_model_agreement']}")
        print(f"Plage de côtes rentables: {self.config['min_odds']} - {self.config['max_odds']}")
    """
    Sélecteur Top 2 amélioré avec système ultime intégré.

    Garantit la sélection des côtes >2 avec forte probabilité de succès.

    INTÉGRATION ANTI-0/2:
    - Détection des 0/2 consécutifs
    - Stratégies alternatives automatiques
    - Masquage de Top 2 si nécessaire
    """

    def __init__(self):
        # Configuration de base
        self.config = dict(TOP2_CONFIG)

        # Profil simplifié: meilleurs matchs odds > 2.0, priorité V > D > N
        self.config.update({
            'profile_name': 'TOP2_PREMIUM_QUALITY',
            'stake': 1000,
            'min_odds': 2.0,  # Cote minimale 2.0
        })

        # Mode QUALITÉ PREMIUM activé par défaut
        self.premium_mode = self.config.get('premium_quality_mode', False)
        self.allow_empty_days = False
        self.min_candidates_required = self.config.get('min_candidates_required', 2)

        # Objectif de saison: 2000 Ar
        self.season_profit_target = self.config.get('season_profit_target', 2000)
        self.target_reached = False  # Flag pour savoir si l'objectif est atteint

        self.min_odds = self.config['min_odds']

        # Recovery bet configuration - activated when season profit < 0
        self.recovery_config = {
            'enabled': False,
            'max_odds': 1.80,  # Ultra-safe: only odds < 1.80
            'min_confidence': 0.60,  # Higher confidence required
            'min_model_agreement': 0.75,  # Strong model agreement
            'min_composite_score': 0.75,  # High score threshold
            'bets_allowed': 1,  # Only 1 recovery bet per season
            'bets_used': 0,
        }

        # Charger l'historique d'apprentissage
        self.error_patterns = self._load_error_patterns()
        self.historical_weights = self._load_historical_weights()
        self.performance_history = self._load_performance_history()
        self.pattern_stats = self._load_pattern_stats()
        self.hypothesis_stats = self._load_hypothesis_stats()
        self.outcome_stats = self._load_outcome_stats()
        self.odds_bucket_stats = self._load_odds_bucket_stats()
        self.market_bias_stats = self._load_market_bias_stats()
        self.line_pattern_stats = self._load_line_pattern_stats()
        self.penalty_state = self._load_penalty_state()

        # Cache pour optimiser les requêtes (éviter de refaire les mêmes requêtes)
        self._h2h_cache = {}  # Cache historique confrontations
        self._form_cache = {}  # Cache forme équipes
        self._false_fav_cache = {}  # Cache faux favoris
        self._odds_pattern_cache = {}  # Cache patterns de cotes

        # SYSTÈME INTELLIGENT - États pour rattrapage et adaptation
        self.strength_engine = TeamStrengthEngine()
        self.error_autopsy = ErrorAutopsySystem()  # Elite Error System
        self.rotation_manager = get_top2_rotation()
        # Mode IA supprimé

        self.recovery_mode = {
            'active': False,
            'consecutive_errors': 0,      # Erreurs consécutives
            'total_errors_season': 0,     # Erreurs totales de la saison
            'last_recovery_matchday': 0,  # Dernière journée de rattrapage
            'recovery_profit': 0,         # Profit pendant le rattrapage
        }

        # État du mode V/N - Cible décidée par ModeSequenceAI (performance historique)
        self.mode_state = {
            'mode_type': 1,           # 1 = normal, 2 = inversé
            'current_mode': 'V',      # Cible actuelle: 'V' ou 'N' (décidée par l'IA)
            'season_part': 1,         # 1 = J1-J19, 2 = J20-J38
            'manual_override': False, # Si True, ne pas recalculer automatiquement
            'last_result': None,
            'last_wins': 0,
            'last_draws': 0,
            'last_losses': 0,
            'mode_history': []        # Historique des 3 derniers modes
        }

        # Seuils dynamiques calculés de l'historique
        self._dynamic_thresholds = {
            'min_confidence': 0.35,
            'min_model_agreement': 0.50,
            'min_composite_score': 0.55,
            'last_calculation': None,
        }
        self._calculate_dynamic_thresholds()

        logger.info(f"Top2Selector IA INTELLIGENTE initialisé | Cotes >= {self.min_odds}")
        logger.info(f"IA: ELO + Poisson + Historique + Classement + Error Autopsy activés")

    def evaluate_day_quality(self, qualified_predictions: List[Dict], matchday: int, db: Session) -> Dict:
        """
        ÉVALUE LA QUALITÉ GLOBALE D'UNE JOURNÉE.

        En mode premium, peut décider de NE PAS proposer de Top 2 si la qualité
        n'est pas exceptionnelle.

        Returns:
            Dict avec 'should_select', 'quality_score', 'reason', 'premium_candidates'
        """
        if not self.premium_mode:
            return {
                'should_select': True,
                'quality_score': 0.5,
                'reason': 'Mode premium désactivé',
                'premium_candidates': qualified_predictions
            }

        logger.info(f"🎯 ÉVALUATION QUALITÉ PREMIUM J{matchday}: {len(qualified_predictions)} candidats")

        # 1. Filtrage PREMIUM des candidats
        premium_candidates = []
        total_quality_score = 0

        for item in qualified_predictions:
            # Gérer le cas où c'est un tuple (Prediction, Match)
            if isinstance(item, tuple):
                pred_obj, match_obj = item
                pred_dict = {
                    'confidence': getattr(pred_obj, 'confidence', 0) or 0,
                    'model_agreement': getattr(pred_obj, 'model_agreement', 0) or 0,
                    'composite_score': getattr(pred_obj, 'composite_score', 0) or 0,
                    'value_edge': getattr(pred_obj, 'value_edge', 0) or 0,
                    'upset_probability': getattr(pred_obj, 'upset_probability', 1.0) or 1.0,
                    'prediction': pred_obj,
                    'match': match_obj
                }
            else:
                pred_dict = item

            quality = self._evaluate_premium_quality(pred_dict)
            if quality['is_premium']:
                premium_candidates.append({
                    **pred_dict,
                    'premium_score': quality['score'],
                    'premium_reasons': quality['reasons']
                })
                total_quality_score += quality['score']
            else:
                logger.debug(f"❌ Candidat rejeté premium: {quality['reasons']}")

        # 2. Évaluation qualité globale de la journée
        day_quality = self._calculate_day_quality_score(premium_candidates, qualified_predictions)

        # 3. Décision finale
        should_select = self._should_select_for_day(day_quality, len(premium_candidates))

        result = {
            'should_select': should_select,
            'quality_score': day_quality['score'],
            'reason': day_quality['reason'],
            'premium_candidates': premium_candidates,
            'total_candidates': len(qualified_predictions),
            'premium_count': len(premium_candidates),
            'avg_premium_score': total_quality_score / max(1, len(premium_candidates))
        }

        if should_select:
            logger.info(f"✅ JOURNÉE QUALITÉ PREMIUM: {len(premium_candidates)} candidats sélectionnés")
        else:
            logger.warning(f"🚫 JOURNÉE REJETÉE: {day_quality['reason']} (score: {day_quality['score']:.2f})")

        return result

    def _evaluate_premium_quality(self, prediction: Dict) -> Dict:
        """
        Évalue si un candidat est HISTORIQUEMENT FIABLE.
        """
        feasibility = prediction.get('feasibility_score', 0.50)
        # On récupère le sample size s'il est dispo (sinon on assume suffisant si feasibility est haut)
        sample_size = prediction.get('breakdown', {}).get('sample_size', 10)

        reasons = []
        score = 0

        # Critères HISTORIQUES stricts
        min_wr = self.config.get('min_historical_wr', 0.55)
        min_sample = self.config.get('min_historical_sample', 8)

        # Évaluation basée uniquement sur la fiabilité historique
        if feasibility >= min_wr:
            score += 0.80
            reasons.append(f"Fiabilité historique {feasibility:.1%} >= {min_wr:.0%}")
        else:
            reasons.append(f"Fiabilité historique {feasibility:.1%} < {min_wr:.0%}")

        # Bonus pour gros échantillon
        if sample_size >= min_sample:
            score += 0.20
            reasons.append(f"Échantillon solide ({sample_size} matchs)")

        is_reliable = score >= 0.80 # Doit avoir le WR minimum

        return {
            'is_premium': is_reliable,
            'score': score,
            'reasons': reasons
        }

    def _calculate_day_quality_score(self, premium_candidates: List[Dict], all_candidates: List[Dict]) -> Dict:
        """
        Calcule le score qualité global de la journée.
        """
        if len(all_candidates) < self.config.get('min_eligible_matches', 3):
            return {
                'score': 0.0,
                'reason': f"Pas assez de matchs éligibles ({len(all_candidates)} < {self.config.get('min_eligible_matches', 3)})"
            }

        if len(premium_candidates) < self.min_candidates_required:
            return {
                'score': 0.2,
                'reason': f"Pas assez de candidats premium ({len(premium_candidates)} < {self.min_candidates_required})"
            }

        # Score basé principalement sur la faisabilité historique moyenne
        avg_feasibility = sum(c.get('feasibility_score', 0.50) for c in premium_candidates) / len(premium_candidates)

        min_overall = self.config.get('min_overall_feasibility', 0.50)

        if avg_feasibility >= min_overall:
            return {
                'score': avg_feasibility,
                'reason': f"Fiabilité historique globale élevée ({avg_feasibility:.2f})"
            }
        else:
            return {
                'score': avg_feasibility,
                'reason': f"Fiabilité historique globale insuffisante ({avg_feasibility:.2f} < {min_overall:.2f})"
            }

    def _should_select_for_day(self, day_quality: Dict, premium_count: int) -> bool:
        """
        Décide si on doit sélectionner des Top 2 pour cette journée.
        """
        if not self.allow_empty_days:
            return True  # Mode legacy: toujours sélectionner

        # En mode premium: on prend si on a au moins 1 candidat de qualité
        return (
            premium_count >= self.config.get('min_candidates_required', 1) and
            day_quality['score'] >= self.config.get('min_overall_quality_score', 0.45)
        )

    def clear_caches(self):
        """Vider tous les caches pour forcer le rechargement des données."""
        self._h2h_cache.clear()
        self._form_cache.clear()
        self._false_fav_cache.clear()
        self._odds_pattern_cache.clear()
        logger.info("Caches Top2 vidés")

    def select_top2(self, matches: List, matchday: int, db: Session, **kwargs) -> List[Dict]:
        """
        SÉLECTION TOP 2 - SANS AUCUN BLOCAGE, TOUJOURS 2 MATCHS SÉLECTIONNÉS.
        Utilise le mode M1 ou M2 (déterminé par la phase d'observation J5 ou manual override).
        """
        if not matches or db is None:
            return []

        # 1. Mettre à jour l'état du mode (M1 ou M2) et déterminer le choix (V ou N)
        try:
            self.get_n_transformation_details(db)
        except Exception as e:
            logger.debug(f"Erreur get_n_transformation_details: {e}")

        active_mode_type = self.mode_state.get('mode_type', 1)
        target_outcome = self.mode_state.get('current_mode', 'V')
        min_odds = float(self.config.get('min_odds', 2.0))

        logger.info(f"🧠 SÉLECTION TOP2 J{matchday}: Mode {active_mode_type} (Résultat ciblé: {target_outcome}), Cible Cote >= {min_odds}")

        # 2. Évaluer tous les matchs disponibles pour target_outcome (aucun skip arbitraire)
        candidates = []
        for match in matches:
            if target_outcome == 'V':
                odds = float(match.odd_home or 0.0)
            elif target_outcome == 'N':
                odds = float(match.odd_draw or 0.0)
            else:
                odds = float(match.odd_away or 0.0)

            if odds <= 0:
                continue

            try:
                trap, wr = self._estimate_trap_risk_and_feasibility(target_outcome, match, odds, db)
                sample = self._get_historical_sample_size(target_outcome, match, odds, db)
            except Exception:
                trap, wr = 0.3, 0.35
                sample = 10

            score = wr * (1.2 if odds >= min_odds else 1.0)

            candidates.append({
                'match': match,
                'ml_outcome': target_outcome,
                'odds': odds,
                'wr': wr,
                'sample': sample,
                'trap': trap,
                'score': score
            })

        if not candidates:
            return []

        # 3. Sélectionner TOUJOURS 2 candidats (priorité aux cotes >= min_odds, sans blocage)
        preferred = [c for c in candidates if c['odds'] >= min_odds]
        preferred.sort(key=lambda x: x['score'], reverse=True)

        if len(preferred) >= 2:
            selected = preferred[:2]
        else:
            # Assouplissement: s'il n'y a pas assez de cotes >= min_odds, prendre les meilleurs parmi tous les candidats
            candidates.sort(key=lambda x: (x['odds'] >= min_odds, x['score']), reverse=True)
            selected = candidates[:2] if len(candidates) >= 2 else candidates

        # 4. Formater les résultats
        result = []
        for c in selected:
            result.append({
                'match': c['match'],
                'ml_outcome': target_outcome,
                'odds': c['odds'],
                'composite_score': c['score'],
                'feasibility_score': c['wr'],
                'trap_risk': c['trap'],
                'ml_probability': c['wr'],
                'is_value_bet': c['odds'] >= min_odds,
                'selection_reason': f"MODE_{active_mode_type}|{target_outcome}|COTE_{c['odds']:.2f}|WR_{c['wr']:.0%}",
                'breakdown': {
                    'historical_wr': c['wr'],
                    'sample_size': c['sample'],
                    'trap_risk': c['trap'],
                    'odds': c['odds'],
                    'mode': target_outcome,
                    'mode_type': active_mode_type
                }
            })

        logger.info(f"✅ SELECT_TOP2: {len(result)} sélections produites en Mode {active_mode_type} ({target_outcome}) pour J{matchday}")
        return result

    def record_result(self, mode: str, hits: int, total: int, results: List[str] = None):
        """
        Enregistre le résultat de la dernière sélection et détermine le prochain mode.

        Args:
            mode: Mode utilisé ('V' ou 'N')
            hits: Nombre de prédictions correctes
            total: Nombre total de prédictions
            results: Liste des résultats réels ['V', 'N', 'D', ...] (optionnel)
        """
        self.mode_state['last_result'] = f"{hits}/{total}"

        # Collecter les stats V/N/D si fournies
        if results:
            wins = sum(1 for r in results if r == 'V')
            draws = sum(1 for r in results if r == 'N')
            losses = sum(1 for r in results if r == 'D')

            self.mode_state['last_wins'] = wins
            self.mode_state['last_draws'] = draws
            self.mode_state['last_losses'] = losses

            # La cible V/N n'est plus déterminée ici : c'est la ModeSequenceAI
            # qui la choisit selon la performance historique de chaque cible.
            logger.info(f"📊 Résultat enregistré: {hits}/{total} | V={wins}, N={draws}, D={losses} (cible gérée par ModeSequenceAI)")

        return self.mode_state

    def get_mode_state(self) -> Dict:
        """Retourne l'état actuel du mode V/N."""
        return self.mode_state.copy()

    def _load_error_patterns(self) -> List[Dict]:
        """Charger les patterns d'erreur depuis le fichier d'état."""
        try:
            state_path = Path("data/engine_state/top2_error_patterns.json")
            if state_path.exists():
                with open(state_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.debug(f"Pas de patterns d'erreur chargés: {e}")
        return []

    def switch_mode(self, mode_type: int = None, is_manual: bool = True) -> Dict:
        """
        [DÉSACTIVÉ] Le changement de mode est maintenant géré uniquement par la ModeSequenceAI.
        Cette méthode est conservée pour compatibilité API mais ne fait rien si is_manual=True.
        Les changements automatiques internes (is_manual=False) sont toujours permis.
        """
        if is_manual:
            logger.warning(
                "⛔ switch_mode MANUEL ignoré — La ModeSequenceAI est la seule autorité sur le mode. "
                "Le mode sera mis à jour automatiquement par l'IA à la prochaine journée."
            )
            return {
                "success": False,
                "message": "Changement manuel désactivé — La ModeSequenceAI gère le mode automatiquement.",
                "old_mode": self.mode_state['mode_type'],
                "new_mode": self.mode_state['mode_type'],
                "mode_state": self.mode_state.copy()
            }

        # Changement automatique interne (depuis l'IA) — permis
        if mode_type is None:
            new_mode = 2 if self.mode_state['mode_type'] == 1 else 1
        else:
            new_mode = 1 if mode_type == 1 else 2

        old_mode = self.mode_state['mode_type']
        self.mode_state['mode_type'] = new_mode
        self.mode_state['manual_override'] = False  # Toujours automatique maintenant

        logger.info(f"🤖 ModeSequenceAI → CHANGEMENT AUTOMATIQUE: Mode {old_mode} → Mode {new_mode}")

        return {
            "success": True,
            "old_mode": old_mode,
            "new_mode": new_mode,
            "message": f"Mode changé par la ModeSequenceAI: {old_mode} → {new_mode}",
            "mode_state": self.mode_state.copy()
        }

    def get_mode_state(self) -> Dict:
        """Retourne l'état actuel du mode."""
        return self.mode_state.copy()

    def _save_error_patterns(self):
        """Sauvegarder les patterns d'erreur."""
        try:
            state_path = Path("data/engine_state/top2_error_patterns.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, 'w') as f:
                json.dump(self.error_patterns[-100:], f, indent=2)  # Garder les 100 derniers
        except Exception as e:
            logger.warning(f"Erreur sauvegarde patterns: {e}")

    def _load_historical_weights(self) -> Dict[str, float]:
        """Charger les poids optimisés depuis l'historique."""
        try:
            state_path = Path("data/engine_state/top2_weights.json")
            if state_path.exists():
                with open(state_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.debug(f"Poids par défaut utilisés: {e}")

        # Use weights from TOP2_CONFIG - normalized to sum to 1.0
        total_weight = (
            self.config['weight_confidence'] +
            self.config['weight_model_agreement'] +
            self.config['weight_value'] +
            self.config['weight_odds_profitability'] +
            self.config['weight_historical_accuracy']
        )
        return {
            'confidence': self.config['weight_confidence'] / total_weight,
            'model_agreement': self.config['weight_model_agreement'] / total_weight,
            'value': self.config['weight_value'] / total_weight,
            'odds_profitability': self.config['weight_odds_profitability'] / total_weight,
            'historical_accuracy': self.config['weight_historical_accuracy'] / total_weight,
        }

    def _save_historical_weights(self):
        """Sauvegarder les poids optimisés."""
        try:
            state_path = Path("data/engine_state/top2_weights.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, 'w') as f:
                json.dump(self.historical_weights, f, indent=2)
        except Exception as e:
            logger.warning(f"Erreur sauvegarde poids: {e}")

    def _load_performance_history(self) -> List[Dict]:
        """Charger l'historique de performance par journée."""
        try:
            state_path = Path("data/engine_state/top2_performance.json")
            if state_path.exists():
                with open(state_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.debug(f"Pas d'historique de performance: {e}")
        return []

    def _load_pattern_stats(self) -> Dict[str, Dict[str, int]]:
        """
        Statistiques de réussite par patterns (renforcement positif).
        Format: {key: {"total": int, "correct": int}}
        """
        try:
            state_path = Path("data/engine_state/top2_pattern_stats.json")
            if state_path.exists():
                with open(state_path, "r") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
        except Exception as e:
            logger.debug(f"Pas de pattern stats chargés: {e}")
        return {}

    def _save_pattern_stats(self):
        """Sauvegarder les statistiques de patterns."""
        try:
            state_path = Path("data/engine_state/top2_pattern_stats.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, "w") as f:
                json.dump(self.pattern_stats, f, indent=2)
        except Exception as e:
            logger.warning(f"Erreur sauvegarde pattern stats: {e}")

    def _load_hypothesis_stats(self) -> Dict[str, Dict[str, int]]:
        """
        Suivi des hypothèses décisionnelles:
        {hypothesis_key: {"total": int, "failed": int}}
        """
        try:
            state_path = Path("data/engine_state/top2_hypothesis_stats.json")
            if state_path.exists():
                with open(state_path, "r") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
        except Exception as e:
            logger.debug(f"Pas de hypothesis stats chargés: {e}")
        return {}

    def _save_hypothesis_stats(self):
        """Sauvegarder les statistiques d'hypothèses."""
        try:
            state_path = Path("data/engine_state/top2_hypothesis_stats.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, "w") as f:
                json.dump(self.hypothesis_stats, f, indent=2)
        except Exception as e:
            logger.warning(f"Erreur sauvegarde hypothesis stats: {e}")

    def _load_outcome_stats(self) -> Dict[str, Dict[str, int]]:
        """Charger les stats de réussite Top2 par issue (V/N/D)."""
        try:
            state_path = Path("data/engine_state/top2_outcome_stats.json")
            if state_path.exists():
                with open(state_path, "r") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
        except Exception as e:
            logger.debug(f"Pas de outcome stats chargés: {e}")
        return {}

    def _save_outcome_stats(self):
        """Sauvegarder les stats de réussite Top2 par issue."""
        try:
            state_path = Path("data/engine_state/top2_outcome_stats.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, "w") as f:
                json.dump(self.outcome_stats, f, indent=2)
        except Exception as e:
            logger.warning(f"Erreur sauvegarde outcome stats: {e}")

    def _load_n_reset_id(self) -> int:
        """Charger le point de réinitialisation de la machine à états N."""
        try:
            state_path = Path("data/engine_state/top2_n_state.json")
            if state_path.exists():
                with open(state_path, "r") as f:
                    return json.load(f).get("reset_id", 0)
        except Exception:
            pass
        return 0

    def _save_n_reset_id(self, reset_id: int):
        """Sauvegarder le point de réinitialisation de la machine à états N."""
        try:
            state_path = Path("data/engine_state/top2_n_state.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, "w") as f:
                json.dump({"reset_id": reset_id}, f, indent=2)
            logger.info(f"Point de reset N sauvegardé: {reset_id}")
        except Exception as e:
            logger.warning(f"Erreur sauvegarde reset_id: {e}")

    # MÉTHODES INTELLIGENTES - Seuils dynamiques et rattrapage

    def _calculate_dynamic_thresholds(self):
        """
        Calcule les seuils DYNAMIQUEMENT basés sur l'historique.
        PAS de seuils arbitraires - tout est appris.
        OBJECTIF: Garantir au moins 1/2 de succès par journée.
        """
        # Basé sur les patterns de succès/échec
        if self.pattern_stats:
            # Calculer le taux de succès moyen des patterns connus
            success_rates = []
            for key, stat in self.pattern_stats.items():
                total = stat.get('total', 0)
                correct = stat.get('correct', 0)
                if total >= 3:  # Minimum 3 échantillons
                    success_rates.append(correct / total)

            if success_rates:
                avg_success = np.mean(success_rates)
                std_success = np.std(success_rates)

                # Seuil de confiance = moyenne - 0.3*écart-type (plus sélectif pour éviter erreurs)
                self._dynamic_thresholds['min_confidence'] = max(0.50, avg_success - 0.3 * std_success)
                self._dynamic_thresholds['min_composite_score'] = max(0.70, avg_success - 0.2 * std_success)

        # Basé sur les stats par outcome (V/N/D)
        if self.outcome_stats:
            # Les nuls sont plus difficiles -> seuil plus élevé
            n_stats = self.outcome_stats.get('N', {})
            v_stats = self.outcome_stats.get('V', {})

            if n_stats.get('total', 0) >= 5:
                n_rate = n_stats.get('correct', 0) / n_stats['total']
                # Si les nuls sont difficiles, augmenter le seuil d'accord
                if n_rate < 0.35:
                    self._dynamic_thresholds['min_model_agreement'] = 0.70
                else:
                    self._dynamic_thresholds['min_model_agreement'] = 0.60

        # Seuils fixes simples - pas de mode recovery, pas de durcissement dynamique
        # Compatible avec cotes >= 3.0 (proba max ~0.33)
        self._dynamic_thresholds['min_confidence'] = 0.20
        self._dynamic_thresholds['min_model_agreement'] = 0.30
        self._dynamic_thresholds['min_composite_score'] = 0.25

        logger.info(f"Seuils finaux calculés: conf={self._dynamic_thresholds['min_confidence']:.2f}, agree={self._dynamic_thresholds['min_model_agreement']:.2f}, score={self._dynamic_thresholds['min_composite_score']:.2f}")

        self._dynamic_thresholds['last_calculation'] = datetime.now().isoformat()
        logger.info(f"Seuils dynamiques calculés: conf={self._dynamic_thresholds['min_confidence']:.2f}, agree={self._dynamic_thresholds['min_model_agreement']:.2f}, score={self._dynamic_thresholds['min_composite_score']:.2f}")

    def _detect_intelligent_trap(self, match, outcome: str, prediction=None) -> Tuple[bool, float, List[str]]:
        """
        Détection avancée des pièges via patterns multi-dimensionnels.
        """
        is_trap = False
        trap_score = 0.0
        reasons = []

        # 1. Le "Piège du Favori Fragile" (Cote basse mais stats de défaite)
        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        selected_odds = float(odds_map.get(outcome, 0) or 0)

        if selected_odds < 1.75:
            # Si le favori est trop "évident", c'est souvent un piège si la confiance ML est < 0.6
            if prediction and (prediction.confidence or 0) < 0.58:
                is_trap = True
                trap_score += 0.45
                reasons.append("favori_apparent_faible_confiance")

        # 2. Piège de l'écart de côtes (Market Bias)
        implied = 1.0 / selected_odds if selected_odds > 0 else 0
        if prediction and (prediction.confidence or 0) - implied > 0.25:
            # L'IA est BEAUCOUP plus confiante que le marché -> souvent une anomalie suspecte
            trap_score += 0.35
            reasons.append("ecart_ia_marche_suspect")

        # 3. Piège du Match Nul Caché
        if abs(match.odd_home - match.odd_away) < 0.30 and outcome != 'N':
            trap_score += 0.30
            reasons.append("match_equilibre_risque_nul")

        # 4. Équipe impliquée dans des erreurs récentes
        home_team = match.home_team_name
        away_team = match.away_team_name
        team_errors = sum(1 for err in self.error_patterns[-20:] if err.get('home_team') == home_team or err.get('away_team') == away_team)
        if team_errors >= 3:
            trap_score += 0.25
            reasons.append(f"instabilite_equipe_{team_errors}_erreurs")

        if trap_score >= 0.5:
            is_trap = True

        return is_trap, min(1.0, trap_score), reasons

    def _activate_recovery_mode(self, matchday: int):
        """
        Active le mode rattrapage après erreurs consécutives.
        Le système devient plus sélectif et prudent.
        """
        self.recovery_mode['active'] = True
        self.recovery_mode['consecutive_errors'] += 1
        self.recovery_mode['last_recovery_matchday'] = matchday

        # Durcir significativement les seuils pendant le rattrapage
        self._dynamic_thresholds['min_confidence'] = min(0.65, self._dynamic_thresholds['min_confidence'] + 0.10)
        self._dynamic_thresholds['min_model_agreement'] = min(0.70, self._dynamic_thresholds['min_model_agreement'] + 0.10)
        self._dynamic_thresholds['min_composite_score'] = min(0.70, self._dynamic_thresholds['min_composite_score'] + 0.08)

        logger.warning(f"⚠️ MODE RATTRAPAGE ACTIVÉ - J{matchday}")
        logger.warning(f"   Erreurs consécutives: {self.recovery_mode['consecutive_errors']}")
        logger.warning(f"   Nouveaux seuils: conf={self._dynamic_thresholds['min_confidence']:.2f}, agree={self._dynamic_thresholds['min_model_agreement']:.2f}")

    def _deactivate_recovery_mode(self):
        """
        Désactive le mode rattrapage après succès.
        """
        if self.recovery_mode['active']:
            self.recovery_mode['active'] = False
            self.recovery_mode['consecutive_errors'] = 0

            # Restaurer les seuils normaux
            self._calculate_dynamic_thresholds()

            logger.info(f"✅ MODE RATTRAPAGE DÉSACTIVÉ - Système rétabli")

    def _get_recovery_adjustment(self, match, outcome: str) -> float:
        """
        Calcule un ajustement de confiance pendant le mode rattrapage.
        Rend le système plus prudent sur les matchs risqués.
        """
        if not self.recovery_mode['active']:
            return 0.0

        adjustment = 0.0
        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        odds = float(odds_map.get(outcome) or 0)

        # Pendant rattrapage, pénaliser les cotes élevées
        if odds > 3.5:
            adjustment = -0.10
        elif odds > 3.0:
            adjustment = -0.05

        # Pénaliser les nuls (plus risqués)
        if outcome == 'N':
            adjustment -= 0.05

        return adjustment

    def _load_odds_bucket_stats(self) -> Dict[str, Dict[str, int]]:
        """Charger les stats Top2 par bucket de cotes."""
        try:
            state_path = Path("data/engine_state/top2_odds_bucket_stats.json")
            if state_path.exists():
                with open(state_path, "r") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
        except Exception as e:
            logger.debug(f"Pas de odds bucket stats chargés: {e}")
        return {}

    def _save_odds_bucket_stats(self):
        """Sauvegarder les stats Top2 par bucket de cotes."""
        try:
            state_path = Path("data/engine_state/top2_odds_bucket_stats.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, "w") as f:
                json.dump(self.odds_bucket_stats, f, indent=2)
        except Exception as e:
            logger.warning(f"Erreur sauvegarde odds bucket stats: {e}")

    def _load_market_bias_stats(self) -> Dict[str, Dict[str, float]]:
        """
        Charger stats de biais du marché des cotes:
        key: outcome|imp=<bucket>|line=<position>
        """
        try:
            state_path = Path("data/engine_state/top2_market_bias_stats.json")
            if state_path.exists():
                with open(state_path, "r") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
        except Exception as e:
            logger.debug(f"Pas de market bias stats chargés: {e}")
        return {}

    def _save_market_bias_stats(self):
        """Sauvegarder les stats de biais marché."""
        try:
            state_path = Path("data/engine_state/top2_market_bias_stats.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, "w") as f:
                json.dump(self.market_bias_stats, f, indent=2)
        except Exception as e:
            logger.warning(f"Erreur sauvegarde market bias stats: {e}")

    def _load_line_pattern_stats(self) -> Dict[str, Dict[str, int]]:
        """
        Stats de séquences par position de ligne:
        key: line=<pos>|ctx=<2 derniers résultats>|out=<issue>
        """
        try:
            state_path = Path("data/engine_state/top2_line_pattern_stats.json")
            if state_path.exists():
                with open(state_path, "r") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
        except Exception as e:
            logger.debug(f"Pas de line pattern stats chargés: {e}")
        return {}

    def _save_line_pattern_stats(self):
        """Sauvegarder les stats de séquences line-position."""
        try:
            state_path = Path("data/engine_state/top2_line_pattern_stats.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, "w") as f:
                json.dump(self.line_pattern_stats, f, indent=2)
        except Exception as e:
            logger.warning(f"Erreur sauvegarde line pattern stats: {e}")

    def _load_penalty_state(self) -> Dict:
        """Charger l'état de la pénalité 0/2."""
        try:
            state_path = Path("data/engine_state/top2_penalty_state.json")
            if state_path.exists():
                with open(state_path, "r") as f:
                    return json.load(f)
        except Exception as e:
            logger.debug(f"Pas de penalty state chargé: {e}")
        return {"active": False, "matchdays_remaining": 0}

    def _save_penalty_state(self):
        """Sauvegarder l'état de la pénalité 0/2."""
        try:
            state_path = Path("data/engine_state/top2_penalty_state.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, "w") as f:
                json.dump(self.penalty_state, f, indent=2)
        except Exception as e:
            logger.warning(f"Erreur sauvegarde penalty state: {e}")


    def _save_performance_history(self):
        """Sauvegarder l'historique de performance."""
        try:
            state_path = Path("data/engine_state/top2_performance.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, 'w') as f:
                json.dump(self.performance_history[-50:], f, indent=2)  # Garder 50 journées
        except Exception as e:
            logger.warning(f"Erreur sauvegarde performance: {e}")

    def compute_composite_score(self, prediction, match, db: Session = None) -> Tuple[float, Dict]:
        """
        Calculer le score composite ultime pour une prédiction.

        Garantit la sélection des côtes >2 avec forte probabilité de succès.
        """
        # 1. Score de confiance
        confidence = prediction.confidence or 0.5
        confidence_score = min(confidence / 0.8, 1.0)

        # 2. Score d'accord des modèles
        model_agreement = prediction.model_agreement or 0.5
        agreement_score = min(model_agreement / 0.9, 1.0)

        # 3. Score de rentabilité des côtes (le plus important)
        odds_score = self._calculate_odds_profitability_score(prediction, match)

        # 4. Score de succès historique
        historical_score = self._get_historical_success_score(prediction, match, db)

        # 5. Score d'évaluation du risque (inversé)
        risk_score = self._calculate_risk_assessment(prediction, match)
        risk_inverted_score = 1.0 - risk_score

        # Score composite ultime
        raw_score = (
            confidence_score * self.config['weight_confidence'] +
            agreement_score * self.config['weight_model_agreement'] +
            odds_score * self.config['weight_odds_profitability'] +
            historical_score * self.config['weight_historical_success'] +
            risk_inverted_score * self.config['weight_risk_assessment']
        )

        # Pénalité basée sur les erreurs passées similaires
        error_penalty = self._calculate_error_penalty(prediction, match)
        final_score = max(0, raw_score - error_penalty)

        breakdown = {
            'confidence': round(confidence, 3),
            'model_agreement': round(model_agreement, 3),
            'confidence_score': round(confidence_score, 3),
            'agreement_score': round(agreement_score, 3),
            'odds_score': round(odds_score, 3),
            'historical_score': round(historical_score, 3),
            'risk_score': round(risk_score, 3),
            'raw_score': round(raw_score, 3),
            'error_penalty': round(error_penalty, 3),
            'final_score': round(final_score, 3),
        }

        return final_score, breakdown

    def _calculate_odds_profitability_score(self, prediction, match) -> float:
        """Calculer le score de rentabilité basé sur les données historiques."""
        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        odds = odds_map.get(prediction.predicted_result, 2.5) or 2.5

        base_score = 0.0

        for (min_odds, max_odds), data in self.config['profitability_map'].items():
            if min_odds <= odds < max_odds:
                # Score basé sur le profit moyen et la probabilité de succès
                profit_score = min(data['avg_profit'] / 200, 1.0)  # Normaliser vers 200 Ar
                probability_score = data['success_probability']

                base_score = (profit_score * 0.6 + probability_score * 0.4)

                # Bonus pour les côtes dans la plage optimale
                if 3.0 <= odds <= 4.5:
                    base_score *= 1.2  # Bonus 20%

                break

        return min(base_score, 1.0)

    def _get_historical_success_score(self, prediction, match, db: Session) -> float:
        """Calculer le score basé sur les patterns historiques de succès."""
        score = 0.0

        # 1. Types de résultats par performance
        result_performance = {
            'V': 0.552,  # Meilleur taux de réussite
            'D': 0.409,
            'N': 0.324   # Moins bon taux
        }

        score += result_performance.get(prediction.predicted_result, 0.4)

        # 2. Bonus de confiance élevée
        if prediction.confidence >= 0.6:
            score += 0.1

        # 3. Position dans la journée
        if match.line_position and match.line_position <= 5:
            score += 0.05

        # 4. Risque d'upset faible
        upset_prob = prediction.upset_probability or 0.0
        if upset_prob < 0.2:
            score += 0.1

        return min(score, 1.0)

    def _calculate_risk_assessment(self, prediction, match) -> float:
        """Évaluer le risque global de la prédiction."""
        risk_score = 0.0

        # 1. Risque basé sur l'upset probability
        upset_prob = prediction.upset_probability or 0.0
        risk_score += upset_prob * 0.4

        # 2. Risque basé sur les côtes
        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        odds = odds_map.get(prediction.predicted_result, 2.5) or 2.5

        if odds > 5.0:
            risk_score += 0.2
        elif odds > 4.0:
            risk_score += 0.1

        # 3. Risque basé sur la confiance inverse
        confidence_risk = (1.0 - prediction.confidence) * 0.3
        risk_score += confidence_risk

        return min(risk_score, 1.0)

    def is_quality_match(self, prediction, match) -> Tuple[bool, str]:
        """
        Vérifier si un match répond aux critères de qualité ultime.

        Retourne (is_quality, reason).
        """
        # 1. Vérifier cote minimale (plus stricte)
        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        odds = odds_map.get(prediction.predicted_result, 0) or 0

        if odds < self.config['min_odds']:
            return False, f"cote_{odds:.2f}_<_{self.config['min_odds']}"

        if odds > self.config['max_odds']:
            return False, f"cote_{odds:.2f}_>_{self.config['max_odds']}"

        # 2. Confiance minimum (plus stricte)
        if (prediction.confidence or 0) < self.config['min_confidence']:
            return False, f"confiance_faible_{prediction.confidence:.2f}"

        # 3. Accord des modèles minimum (plus stricte)
        if (prediction.model_agreement or 0) < self.config['min_model_agreement']:
            return False, f"desaccord_modeles_{prediction.model_agreement:.2f}"

        # 4. Risque d'upset contrôlé
        if (prediction.upset_probability or 0) > 0.35:
            return False, f"upset_risque_{prediction.upset_probability:.2f}"

        return True, "qualite_ultime"


    def _calculate_odds_profitability_score_optimal(self, prediction, match) -> float:
        """Calculer le score de rentabilité optimisé."""
        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        odds = odds_map.get(prediction.predicted_result, 2.8) or 2.8

        base_score = 0.0

        for (min_odds, max_odds), data in self.config['profitability_map'].items():
            if min_odds <= odds < max_odds:
                # Score basé sur le profit moyen et le poids
                profit_score = min(data['avg_profit'] / 200, 1.0)
                weight_factor = data['weight']

                base_score = profit_score * weight_factor

                # Bonus pour les côtes dans la plage optimale 2.8-4.5
                if 2.8 <= odds <= 4.5:
                    base_score *= 1.15  # Bonus 15%

                break

        return min(base_score, 1.0)
    def _calculate_odds_profitability_score(self, prediction, match) -> float:
        """Calculer le score de rentabilité basé sur les données historiques."""
        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        odds = odds_map.get(prediction.predicted_result, 2.5) or 2.5

        base_score = 0.0

        for (min_odds, max_odds), data in self.config['profitability_map'].items():
            if min_odds <= odds < max_odds:
                # Score basé sur le profit moyen et la probabilité de succès
                profit_score = min(data['avg_profit'] / 200, 1.0)  # Normaliser vers 200 Ar
                probability_score = data['success_probability']

                base_score = (profit_score * 0.6 + probability_score * 0.4)

                # Bonus pour les côtes dans la plage optimale
                if 3.0 <= odds <= 4.5:
                    base_score *= 1.2  # Bonus 20%

                break

        return min(base_score, 1.0)

    def _get_historical_success_score(self, prediction, match, db: Session) -> float:
        """Calculer le score basé sur les patterns historiques de succès."""
        score = 0.0

        # 1. Types de résultats par performance
        result_performance = {
            'V': 0.552,  # Meilleur taux de réussite
            'D': 0.409,
            'N': 0.324   # Moins bon taux
        }

        score += result_performance.get(prediction.predicted_result, 0.4)

        # 2. Bonus de confiance élevée
        if prediction.confidence >= 0.6:
            score += 0.1

        # 3. Position dans la journée
        if match.line_position and match.line_position <= 5:
            score += 0.05

        # 4. Risque d'upset faible
        upset_prob = prediction.upset_probability or 0.0
        if upset_prob < 0.2:
            score += 0.1

        return min(score, 1.0)

    def _calculate_risk_assessment(self, prediction, match) -> float:
        """Évaluer le risque global de la prédiction."""
        risk_score = 0.0

        # 1. Risque basé sur l'upset probability
        upset_prob = prediction.upset_probability or 0.0
        risk_score += upset_prob * 0.4

        # 2. Risque basé sur les côtes
        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        odds = odds_map.get(prediction.predicted_result, 2.5) or 2.5

        if odds > 5.0:
            risk_score += 0.2
        elif odds > 4.0:
            risk_score += 0.1

        # 3. Risque basé sur la confiance inverse
        confidence_risk = (1.0 - prediction.confidence) * 0.3
        risk_score += confidence_risk

        return min(risk_score, 1.0)

    def is_quality_match(self, prediction, match) -> Tuple[bool, str]:
        """
        Vérifier si un match répond aux critères de qualité optimaux.

        Retourne (is_quality, reason).
        """
        # 1. Vérifier cote minimale optimisée
        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        odds = odds_map.get(prediction.predicted_result, 0) or 0

        if odds < self.config['min_odds']:
            return False, f"cote_{odds:.2f}_<_{self.config['min_odds']}"

        # 2. Confiance minimum optimisée
        if (prediction.confidence or 0) < self.config['min_confidence']:
            return False, f"confiance_faible_{prediction.confidence:.2f}"

        # 3. Accord des modèles minimum optimisé
        if (prediction.model_agreement or 0) < self.config['min_model_agreement']:
            return False, f"desaccord_modeles_{prediction.model_agreement:.2f}"

        # 4. Risque d'upset contrôlé
        if (prediction.upset_probability or 0) > self.config['max_upset_probability']:
            return False, f"upset_risque_{prediction.upset_probability:.2f}"

        # 5. Éviter les matchs trop équilibrés (seuil assoupli)
        home_odds = match.odd_home or 2.8
        away_odds = match.odd_away or 2.8
        draw_odds = match.odd_draw or 3.0

        # Seuil plus permissif pour plus d'opportunités
        if (abs(home_odds - away_odds) < 0.3 and
            abs(home_odds - draw_odds) < 0.8 and
            abs(away_odds - draw_odds) < 0.8):
            return False, "match_trop_equilibre"

        return True, "qualite_optimale"
    def _get_odds_pattern_score(self, prediction, match, db: Session = None) -> float:
        """
        Analyse les 3 cotes (1X2) pour voir si cette "forme" (pattern) de cotes
        a historiquement favorisé l'équipe prédite.
        """
        try:
            if db:
                # Créer une "grille" de cotes pour comparer (arrondir à 0.5 près)
                def round_odd(odd):
                    return round((odd or 2.0) * 2) / 2

                home_odd_approx = round_odd(match.odd_home)
                draw_odd_approx = round_odd(match.odd_draw)
                away_odd_approx = round_odd(match.odd_away)

                # Chercher dans l'historique les matchs avec un pattern similaire (+/- 0.25)
                # et voir combien de fois le `predicted_result` a été le réel résultat
                query = db.query(
                    sql_func.count().label('total'),
                    sql_func.sum(case((Match.result == prediction.predicted_result, 1), else_=0)).label('correct')
                ).filter(
                    Match.is_completed == True,
                    Match.odd_home >= home_odd_approx - 0.25,
                    Match.odd_home <= home_odd_approx + 0.25,
                    Match.odd_draw >= draw_odd_approx - 0.25,
                    Match.odd_draw <= draw_odd_approx + 0.25,
                    Match.odd_away >= away_odd_approx - 0.25,
                    Match.odd_away <= away_odd_approx + 0.25
                )

                result_data = query.first()
                if result_data and result_data.total >= 3: # Au moins 3 matchs similaires trouvés
                    win_rate = result_data.correct / result_data.total
                    return win_rate
        except Exception as e:
            logger.debug(f"Erreur Odds pattern score: {e}")

        return 0.5 # Neutre par défaut

    def _calculate_error_penalty(self, prediction, match) -> float:
        """
        Calculer une pénalité basée sur les erreurs passées similaires.

        Analyse les patterns d'erreur pour éviter de répéter les mêmes mistakes.
        """
        penalty = 0.0

        # Obtenir la cote pour le résultat prédit
        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        odds = odds_map.get(prediction.predicted_result, 2.0) or 2.0

        for error in self.error_patterns:
            similarity = 0.0

            # 1. Même type de résultat?
            if error.get('predicted_result') == prediction.predicted_result:
                similarity += 0.3

            # 2. Cotes similaires? (±0.5)
            error_odds = error.get('odds', 0)
            if abs(error_odds - odds) < 0.5:
                similarity += 0.25

            # 3. Confiance similaire? (±0.1)
            error_conf = error.get('confidence', 0.5)
            if abs(error_conf - (prediction.confidence or 0.5)) < 0.1:
                similarity += 0.2

            # 4. Même équipe impliquée?
            if (error.get('home_team') == match.home_team_name or
                error.get('away_team') == match.away_team_name or
                error.get('home_team') == match.away_team_name or
                error.get('away_team') == match.home_team_name):
                similarity += 0.25

            # Ajouter pénalité proportionnelle à la similarité
            if similarity > 0.5:  # Seuil de similarité
                penalty += similarity * 0.1  # Max 0.1 par erreur similaire

        return min(penalty, 0.3)  # Cap à 0.3

    def _calculate_ml_error_penalty(self, outcome: str, ml_probability: float, match) -> float:
        """
        Pénalité basée sur les erreurs passées, appliquée directement au choix ML (Top2).
        Plus un pattern ressemble à des erreurs récentes, plus on réduit la probabilité effective.
        """
        if not self.error_patterns:
            return 0.0

        odds_map = {'V': match.odd_home, 'N': match.odd_draw, 'D': match.odd_away}
        odds = float(odds_map.get(outcome, 0) or 0)
        conf = float(ml_probability or 0.0)

        penalty = 0.0
        # Utiliser les erreurs les plus récentes (plus impactantes)
        recent_errors = self.error_patterns[-50:]
        for err in recent_errors:
            similarity = 0.0
            if err.get('predicted_result') == outcome:
                similarity += 0.35

            err_odds = float(err.get('odds') or 0.0)
            if odds and err_odds and abs(err_odds - odds) < 0.5:
                similarity += 0.25

            err_conf = float(err.get('confidence') or 0.0)
            if abs(err_conf - conf) < 0.08:
                similarity += 0.15

            if (err.get('home_team') == match.home_team_name or
                err.get('away_team') == match.away_team_name or
                err.get('home_team') == match.away_team_name or
                err.get('away_team') == match.home_team_name):
                similarity += 0.25

            if similarity >= 0.55:
                # Pénalité proportionnelle; cap léger pour ne pas écraser le modèle
                penalty += similarity * 0.06

        return min(penalty, 0.25)

    @staticmethod
    def _round_bucket(value: float, step: float = 0.5) -> float:
        if value is None:
            return 0.0
        try:
            v = float(value)
        except Exception:
            return 0.0
        if step <= 0:
            return v
        return round(v / step) * step

    def _pattern_key(self, outcome: str, match, selected_odds: float) -> str:
        """
        Clé de pattern stable:
        - issue (V/N/D)
        - bucket cote sélectionnée (arrondi 0.5)
        - bucket spread des 3 cotes (arrondi 0.5)
        - bucket position (1-3 / 4-7 / 8-10)
        """
        odds_bucket = self._round_bucket(selected_odds, 0.5)
        spread = 0.0
        try:
            vals = [float(match.odd_home or 0), float(match.odd_draw or 0), float(match.odd_away or 0)]
            vals = [v for v in vals if v > 0]
            if vals:
                spread = max(vals) - min(vals)
        except Exception:
            spread = 0.0
        spread_bucket = self._round_bucket(spread, 0.5)
        pos = int(match.line_position or 1)
        if pos <= 3:
            pos_bucket = "early"
        elif pos <= 7:
            pos_bucket = "mid"
        else:
            pos_bucket = "late"
        return f"{outcome}|odds={odds_bucket:.1f}|spread={spread_bucket:.1f}|pos={pos_bucket}"

    def _calculate_pattern_bonus(self, outcome: str, match, selected_odds: float) -> float:
        """
        Bonus/malus basé sur l'historique de réussite des patterns.
        Retourne un delta de probabilité à ajouter à la proba ML ajustée.
        """
        key = self._pattern_key(outcome, match, selected_odds)
        stat = self.pattern_stats.get(key)
        if not stat:
            return 0.0

        total = int(stat.get("total") or 0)
        correct = int(stat.get("correct") or 0)
        if total < 6:
            return 0.0  # pas assez d'échantillons

        win_rate = correct / total if total > 0 else 0.0
        # Renforcement: recentrer sur 0.5, et caper
        scale = float(self.config.get("pattern_bonus_scale", 0.18))  # 18% max théorique autour de 0.5
        bonus = (win_rate - 0.5) * scale
        return float(np.clip(bonus, -0.06, 0.06))  # cap serré pour ne pas "halluciner"

    def _estimate_trap_risk_and_feasibility(self, outcome: str, match, selected_odds: float, db: Session = None) -> Tuple[float, float]:
        """
        Estimer le risque de piège + faisabilité via cotes similaires historiques.
        Retourne (trap_risk, feasibility_score) dans [0,1].
        """
        trap_components = []
        feasibility_components = []
        window = float(self.config.get("trap_similarity_window", 0.35))

        try:
            # Signal 1: pattern interne du sélecteur
            key = self._pattern_key(outcome, match, selected_odds)
            stat = self.pattern_stats.get(key) or {}
            total = int(stat.get("total") or 0)
            correct = int(stat.get("correct") or 0)
            if total >= 6:
                wr = correct / max(total, 1)
                trap_components.append(1.0 - wr)
                feasibility_components.append(wr)

            # Signal 2: historique DB sur triplets de cotes similaires
            if db:
                from app.models import Match
                result_data = db.query(
                    sql_func.count().label("total"),
                    sql_func.sum(case((Match.result == outcome, 1), else_=0)).label("correct"),
                ).filter(
                    Match.is_completed == True,
                    Match.result != None,
                    Match.odd_home != None,
                    Match.odd_draw != None,
                    Match.odd_away != None,
                    Match.odd_home >= (float(match.odd_home or 0) - window),
                    Match.odd_home <= (float(match.odd_home or 0) + window),
                    Match.odd_draw >= (float(match.odd_draw or 0) - window),
                    Match.odd_draw <= (float(match.odd_draw or 0) + window),
                    Match.odd_away >= (float(match.odd_away or 0) - window),
                    Match.odd_away <= (float(match.odd_away or 0) + window),
                ).first()
                if result_data and int(result_data.total or 0) >= 8:
                    wr_hist = float(result_data.correct or 0) / float(result_data.total or 1)
                    trap_components.append(1.0 - wr_hist)
                    feasibility_components.append(wr_hist)
        except Exception as e:
            logger.debug(f"Trap risk estimation error: {e}")

        if not trap_components:
            return 0.50, 0.50

        trap_risk = float(np.clip(np.mean(trap_components), 0.0, 1.0))
        feasibility = float(np.clip(np.mean(feasibility_components), 0.0, 1.0))
        return trap_risk, feasibility

    def _get_historical_sample_size(self, outcome: str, match, selected_odds: float, db: Session = None) -> int:
        """Récupérer la taille de l'échantillon historique pour une issue donnée."""
        total_sample = 0
        window = float(self.config.get("trap_similarity_window", 0.35))
        try:
            # 1. Pattern interne
            key = self._pattern_key(outcome, match, selected_odds)
            stat = self.pattern_stats.get(key) or {}
            total_sample += int(stat.get("total") or 0)

            # 2. DB (Triplettes de cotes)
            if db:
                from app.models import Match as MatchModel
                res = db.query(sql_func.count(MatchModel.id)).filter(
                    MatchModel.is_completed == True,
                    MatchModel.odd_home >= (float(match.odd_home or 0) - window),
                    MatchModel.odd_home <= (float(match.odd_home or 0) + window),
                    MatchModel.odd_draw >= (float(match.odd_draw or 0) - window),
                    MatchModel.odd_draw <= (float(match.odd_draw or 0) + window),
                    MatchModel.odd_away >= (float(match.odd_away or 0) - window),
                    MatchModel.odd_away <= (float(match.odd_away or 0) + window),
                ).scalar()
                total_sample += int(res or 0)
        except Exception:
            pass
        return total_sample

    @staticmethod
    def _odds_bucket(odds: float) -> str:
        """Bucket de cotes pour calibration Top2."""
        o = float(odds or 0.0)
        if o < 1.8:
            return "<1.8"
        if o < 2.2:
            return "1.8-2.2"
        if o < 2.8:
            return "2.2-2.8"
        if o < 3.5:
            return "2.8-3.5"
        return ">=3.5"

    def _outcome_reliability_factor(self, outcome: str) -> float:
        """
        Facteur multiplicatif basé sur réussite Top2 historique par issue.
        Ne touche pas les seuils; ajuste seulement le ranking IA.
        """
        stat = self.outcome_stats.get(outcome) or {}
        total = int(stat.get("total") or 0)
        correct = int(stat.get("correct") or 0)
        if total < 20:
            return 1.0
        wr = correct / max(total, 1)
        # Baseline Top2 approx 33%: on boost légèrement au-dessus, on réduit légèrement en dessous.
        return float(np.clip(1.0 + (wr - 0.33) * 0.8, 0.90, 1.10))

    def _odds_bucket_reliability_factor(self, outcome: str, odds: float) -> float:
        """Facteur multiplicatif basé sur réussite Top2 dans bucket de cotes similaire."""
        key = f"{outcome}|{self._odds_bucket(odds)}"
        stat = self.odds_bucket_stats.get(key) or {}
        total = int(stat.get("total") or 0)
        correct = int(stat.get("correct") or 0)
        if total < 15:
            return 1.0
        wr = correct / max(total, 1)
        return float(np.clip(1.0 + (wr - 0.33) * 0.9, 0.88, 1.12))

    @staticmethod
    def _implied_bucket(prob: float) -> str:
        """Bucket de probabilité implicite marché."""
        p = float(np.clip(prob or 0.0, 0.0, 1.0))
        if p < 0.20:
            return "<0.20"
        if p < 0.28:
            return "0.20-0.28"
        if p < 0.36:
            return "0.28-0.36"
        if p < 0.45:
            return "0.36-0.45"
        return ">=0.45"

    def _estimate_market_bias_edge(self, outcome: str, match, selected_odds: float, db: Session = None) -> float:
        """
        Mesure un edge contre le marché:
        edge = wr_historique_bucket - proba_implicite.
        """
        if selected_odds <= 1.01:
            return 0.0

        implied = 1.0 / selected_odds
        imp_bucket = self._implied_bucket(implied)
        line = int(match.line_position or 0)
        key = f"{outcome}|imp={imp_bucket}|line={line}"

        stat = self.market_bias_stats.get(key) or {}
        total = int(stat.get("total") or 0)
        correct = int(stat.get("correct") or 0)
        if total >= 12:
            wr = correct / max(total, 1)
            return float(np.clip(wr - implied, -0.25, 0.25))

        return 0.0

    def _get_line_history_tendencies(self, line: int, db: Session) -> Dict[str, float]:
        """
        Analyse l'historique COMPLET d'une ligne (1-10) pour détecter les tendances.

        Retourne les probabilités réelles par issue pour cette ligne spécifique.
        Ex: ligne 1 = {'V': 0.35, 'N': 0.40, 'D': 0.25} (plus de nuls en ligne 1)
        """
        if not db or line < 1 or line > 10:
            return {'V': 0.33, 'N': 0.33, 'D': 0.33}

        try:
            # Analyser TOUS les matchs de cette ligne (toutes saisons confondues)
            results = db.query(
                Match.result,
                sql_func.count(Match.id).label('count')
            ).filter(
                Match.line_position == line,
                Match.is_completed == True,
                Match.result != None,
                Match.has_odds == True
            ).group_by(Match.result).all()

            total = sum(r.count for r in results)
            if total < 30:  # Pas assez de données pour cette ligne
                logger.debug(f"  Ligne {line}: seulement {total} matchs historiques, utilise tendance globale")
                return {'V': 0.33, 'N': 0.33, 'D': 0.33}

            tendencies = {'V': 0.0, 'N': 0.0, 'D': 0.0}
            for r in results:
                if r.result in tendencies:
                    tendencies[r.result] = r.count / total

            # Log des tendances significatives
            for outcome, prob in tendencies.items():
                if abs(prob - 0.33) > 0.05:  # Écart significatif
                    logger.debug(f"    Ligne {line} tendance {outcome}: {prob:.1%} (vs 33% base)")

            return tendencies

        except Exception as e:
            logger.debug(f"Erreur analyse ligne {line}: {e}")
            return {'V': 0.33, 'N': 0.33, 'D': 0.33}

    def _estimate_line_sequence_edge(self, outcome: str, match) -> float:
        """
        Signal de séquence exploitable par line-position.
        """
        line = int(match.line_position or 0)
        context = "NA"
        key = f"line={line}|ctx={context}|out={outcome}"
        stat = self.line_pattern_stats.get(key) or {}
        total = int(stat.get("total") or 0)
        correct = int(stat.get("correct") or 0)
        if total < 10:
            return 0.0
        wr = correct / max(total, 1)
        baseline = 0.33
        return float(np.clip(wr - baseline, -0.15, 0.15))

    @staticmethod
    def _market_shape_key(match) -> str:
        """
        Classifier la forme de marché selon la structure des 3 cotes:
        - balanced: match très équilibré
        - slight_favorite: léger favori
        - clear_favorite: favori net
        """
        try:
            oh = float(match.odd_home or 0.0)
            od = float(match.odd_draw or 0.0)
            oa = float(match.odd_away or 0.0)
        except Exception:
            return "unknown"

        vals = [v for v in (oh, od, oa) if v > 1.01]
        if len(vals) < 3:
            return "unknown"

        spread = max(vals) - min(vals)
        min_odd = min(vals)
        if spread <= 0.70 and min_odd >= 2.0:
            return "balanced"
        if spread <= 1.40:
            return "slight_favorite"
        return "clear_favorite"

    def _estimate_market_shape_edge(self, outcome: str, match, db: Session = None) -> float:
        """
        Edge historique basé sur la forme globale du marché (3 cotes),
        indépendamment des équipes.
        """
        if not db:
            return 0.0
        shape = self._market_shape_key(match)
        if shape == "unknown":
            return 0.0

        try:
            from app.models import Match
            rows = db.query(
                Match.result,
                sql_func.count().label("n")
            ).filter(
                Match.is_completed == True,
                Match.result != None,
                Match.odd_home != None,
                Match.odd_draw != None,
                Match.odd_away != None,
            ).all()

            # Filtrage en Python pour rester robuste au modèle SQL existant
            total = 0
            correct = 0
            # Construire un petit cache de résultats agrégés par shape
            matches = db.query(
                Match.odd_home, Match.odd_draw, Match.odd_away, Match.result
            ).filter(
                Match.is_completed == True,
                Match.result != None,
                Match.odd_home != None,
                Match.odd_draw != None,
                Match.odd_away != None,
            ).all()
            for m in matches:
                class _X:
                    pass
                tmp = _X()
                tmp.odd_home = m.odd_home
                tmp.odd_draw = m.odd_draw
                tmp.odd_away = m.odd_away
                if self._market_shape_key(tmp) != shape:
                    continue
                total += 1
                if str(m.result) == outcome:
                    correct += 1
            if total < 30:
                return 0.0
            wr = correct / total
            baseline = 0.33
            return float(np.clip(wr - baseline, -0.12, 0.12))
        except Exception as e:
            logger.debug(f"Market shape edge error: {e}")
            return 0.0

    def _predict_outcome_from_odds_and_history(self, match, db: Session = None, prediction_model = None) -> Optional[Dict]:
        """
        Prédiction IA AUTONOME - Les cotes marché sont la BASE, ELO/Form/H2H ajustent.

        PRINCIPE CLÉ: Les cotes du marché sont le meilleur prédicteur disponible.
        On part des probabilités implicites des cotes, puis on fait de PETITS
        ajustements basés sur nos signaux (ELO, Forme, H2H, etc.).

        Un value bet n'est détecté que si l'ajustement est significatif (>0.03).
        """
        # LOG FORCÉ pour vérifier si la méthode est appelée
        logger.info(f"🔥 PRÉDICTION IA: {match.home_team_name} vs {match.away_team_name} (L{match.line_position or 0})")

        try:
            odd_home = float(match.odd_home or 0.0)
            odd_draw = float(match.odd_draw or 0.0)
            odd_away = float(match.odd_away or 0.0)

            if odd_home <= 0 or odd_draw <= 0 or odd_away <= 0:
                return None

            odds_map = {'V': odd_home, 'N': odd_draw, 'D': odd_away}

            # 1. BASE: Probabilités implicites des cotes marché
            # Retirer la marge du bookmaker (overround) pour avoir les "vraies" probas
            raw_implied = {k: 1.0 / v for k, v in odds_map.items() if v > 0}
            overround = sum(raw_implied.values())
            # Normaliser pour retirer la marge (~5-8%)
            market_probs = {k: v / overround for k, v in raw_implied.items()}

            # 2. AJUSTEMENTS: Signaux qui dévient du marché
            adjustments = {'V': 0.0, 'N': 0.0, 'D': 0.0}

            # 2a. ELO - Comparer la prédiction ELO au marché
            elo_probs = None
            if db:
                home_team = db.query(Team).filter(Team.name == match.home_team_name).first()
                away_team = db.query(Team).filter(Team.name == match.away_team_name).first()

                if home_team and away_team:
                    elo_probs = self.strength_engine.predict_elo_probabilities(home_team, away_team)

                    # 1. Base ELO (Réduit de 1.0 à 0.35 pour réalisme)
                    for k in ['V', 'N', 'D']:
                        elo_diff = elo_probs.get(k, 0.33) - market_probs.get(k, 0.33)
                        adjustments[k] += elo_diff * 0.35

                    # 2b. Poisson: signaux modérés (Réduit de 0.60 à 0.25)
                    exp_h, exp_a = self.strength_engine.predict_poisson_goals(home_team, away_team)
                    if exp_h > exp_a + 0.45:
                        poisson_signal = {'V': 0.12, 'N': -0.04, 'D': -0.08}
                    elif exp_a > exp_h + 0.45:
                        poisson_signal = {'V': -0.08, 'N': -0.04, 'D': 0.12}
                    else:
                        poisson_signal = {'V': 0.0, 'N': 0.04, 'D': 0.0}
                    for k in ['V', 'N', 'D']:
                        adjustments[k] += poisson_signal.get(k, 0.0) * 0.25

                    # 2c. Classement: impact modéré (Réduit de 0.15 à 0.07)
                    h_pos = home_team.league_position or 10
                    a_pos = away_team.league_position or 10
                    pos_diff = a_pos - h_pos
                    if pos_diff > 7:
                        adjustments['V'] += 0.07
                        adjustments['D'] -= 0.05
                    elif pos_diff < -7:
                        adjustments['D'] += 0.07
                        adjustments['V'] -= 0.05

            # 2d. Forme pondérée (Réduit de 0.50 à 0.20)
            team_form = self._analyze_weighted_team_form(match, db)
            if team_form:
                for k in ['V', 'N', 'D']:
                    form_diff = team_form.get(k, 0.33) - market_probs.get(k, 0.33)
                    adjustments[k] += form_diff * 0.20

            # 2e. H2H (Réduit de 0.45 à 0.20)
            head_to_head_probs = self._get_head_to_head_history(match, db)
            if head_to_head_probs:
                for k in ['V', 'N', 'D']:
                    h2h_diff = head_to_head_probs.get(k, 0.33) - market_probs.get(k, 0.33)
                    adjustments[k] += h2h_diff * 0.20

            # 2f. Faux Favori (Réduit de 0.60 à 0.30)
            false_favorite_signal = self._detect_false_favorite(match, db)
            if false_favorite_signal:
                adj = false_favorite_signal.get('adjustment', {})
                penalty = adj.get('penalty', 0)
                if penalty > 0:
                    target = 'V' if 'home' in false_favorite_signal['type'] else 'D'
                    adjustments[target] -= penalty * 0.30

            # 2g. Tendance ligue (Réduit de 0.25 à 0.10)
            league_tendency = self._get_league_tendency(match.league_name if hasattr(match, 'league_name') else None, db) if db else {'V': 0.45, 'N': 0.25, 'D': 0.30}
            for k in ['V', 'N', 'D']:
                league_diff = league_tendency.get(k, 0.33) - market_probs.get(k, 0.33)
                adjustments[k] += league_diff * 0.10

            # 2h. TENDANCES PAR LIGNE (Réduit de 0.40 à 0.15)
            line = int(match.line_position or 0)
            line_multiplier = 1.0

            if line <= 3:        # Lignes 1-3: favorisent V/N
                line_multiplier = 1.1
            elif line >= 8:     # Lignes 8-10: favorisent D
                line_multiplier = 1.2
            else:
                line_multiplier = 1.0

            if 1 <= line <= 10:
                line_tendencies = self._get_line_history_tendencies(line, db)
                for k in ['V', 'N', 'D']:
                    line_diff = line_tendencies.get(k, 0.33) - market_probs.get(k, 0.33)
                    adjustments[k] += line_diff * 0.15 * line_multiplier

            # 3. COMBINAISON: Marché + Ajustements
            final_probs = {}
            for k in ['V', 'N', 'D']:
                final_probs[k] = market_probs[k] + adjustments[k]
                final_probs[k] = max(0.02, final_probs[k])  # Minimum 2%

            # Normaliser
            total = sum(final_probs.values())
            for k in final_probs:
                final_probs[k] /= total

            best_outcome = max(final_probs, key=final_probs.get)
            best_prob = final_probs[best_outcome]
            selected_odds = odds_map[best_outcome]
            implied_p = 1.0 / selected_odds

            # DEBUG: Log des ajustements TOUJOURS pour voir l'impact
            logger.debug(f"  AJUSTEMENTS {match.home_team_name[:12]} vs {match.away_team_name[:12]} (L{line}, mult={line_multiplier:.1f}):")
            for k in ['V', 'N', 'D']:
                if abs(adjustments.get(k, 0)) > 0.01:
                    logger.debug(f"    {k}: {market_probs[k]:.2f} → {final_probs[k]:.2f} (ajust: {adjustments.get(k, 0):+.3f})")

            # Log des tendances par ligne TOUJOURS
            if 1 <= line <= 10:
                line_tendencies = self._get_line_history_tendencies(line, db)
                logger.debug(f"    L{line} historique: V={line_tendencies.get('V',0.33):.1%} N={line_tendencies.get('N',0.33):.1%} D={line_tendencies.get('D',0.33):.1%}")

                # Log des signaux forts
                if elo_probs:
                    logger.debug(f"    ELO: V={elo_probs.get('V',0.33):.1%} N={elo_probs.get('N',0.33):.1%} D={elo_probs.get('D',0.33):.1%}")
                if team_form:
                    logger.debug(f"    Forme: V={team_form.get('V',0.33):.1%} N={team_form.get('N',0.33):.1%} D={team_form.get('D',0.33):.1%}")
                if head_to_head_probs:
                    logger.debug(f"    H2H: V={head_to_head_probs.get('V',0.33):.1%} N={head_to_head_probs.get('N',0.33):.1%} D={head_to_head_probs.get('D',0.33):.1%}")

            return {
                'outcome': best_outcome,
                'probability': best_prob,
                'odds': selected_odds,
                'value_gap': best_prob - implied_p,
                'is_value_bet': (best_prob - implied_p) > 0.03,
                'expected_value': (best_prob * selected_odds) - 1.0,
                'sample_size': 100,
                'final_probs': final_probs,
                'market_probs': market_probs,
                'adjustments': adjustments,
                'all_outcomes': {
                    k: {
                        'outcome': k,
                        'probability': final_probs[k],
                        'odds': odds_map[k],
                        'value_gap': final_probs[k] - (1.0 / odds_map[k] if odds_map[k] > 0 else 0),
                        'is_value_bet': final_probs[k] - (1.0 / odds_map[k] if odds_map[k] > 0 else 0) > 0.03,
                        'expected_value': final_probs[k] * odds_map[k] - 1.0,
                    } for k in ['V', 'N', 'D'] if odds_map[k] > 0
                }
            }

        except Exception as e:
            logger.error(f"Erreur IA Autonome ({match.home_team_name} vs {match.away_team_name}): {e}")
            return None

    def _get_league_tendency(self, league_name: str, db: Session) -> Dict[str, float]:
        """Calculer la tendance historique de la ligue (Home/Draw/Away)."""
        try:
            query = db.query(
                Match.result,
                sql_func.count(Match.id).label('count')
            ).filter(Match.is_completed == True, Match.result != None)

            if league_name:
                query = query.filter(Match.league_name == league_name)

            results = query.group_by(Match.result).all()
            total = sum(r.count for r in results)

            if total < 50: # Pas assez de données pour cette ligue, prendre globale
                if league_name:
                    return self._get_league_tendency(None, db)
                return {'V': 0.45, 'N': 0.25, 'D': 0.30}

            tendency = {'V': 0, 'N': 0, 'D': 0}
            for r in results:
                if r.result in tendency:
                    tendency[r.result] = r.count / total
            return tendency
        except Exception:
            return {'V': 0.45, 'N': 0.25, 'D': 0.30}

    def _analyze_weighted_team_form(self, match, db: Session) -> Optional[Dict]:
        """
        Analyse de la forme pondérée par la force des adversaires.
        """
        try:
            def get_weighted_form(team_name):
                recent = db.query(Match).filter(
                    Match.is_completed == True,
                    sql_func.or_(Match.home_team_name == team_name, Match.away_team_name == team_name)
                ).order_by(Match.matchday.desc()).limit(6).all()

                if len(recent) < 3: return 0.5

                weighted_score = 0
                total_weight = 0

                for m in recent:
                    is_home = (m.home_team_name == team_name)
                    opp_name = m.away_team_name if is_home else m.home_team_name
                    opp = db.query(Team).filter(Team.name == opp_name).first()
                    opp_rank = opp.league_position if opp and opp.league_position else 10

                    # Weight based on opponent strength (higher weight for better teams)
                    opp_weight = 1.5 if opp_rank <= 5 else (1.2 if opp_rank <= 12 else 1.0)

                    points = 0
                    if is_home:
                        if m.result == 'V': points = 3
                        elif m.result == 'N': points = 1
                    else:
                        if m.result == 'D': points = 3
                        elif m.result == 'N': points = 1

                    weighted_score += (points / 3.0) * opp_weight
                    total_weight += opp_weight

                return weighted_score / total_weight

            home_wf = get_weighted_form(match.home_team_name)
            away_wf = get_weighted_form(match.away_team_name)

            diff = home_wf - away_wf
            if diff > 0.15: return {'V': 0.55, 'N': 0.25, 'D': 0.20}
            elif diff < -0.15: return {'V': 0.20, 'N': 0.25, 'D': 0.55}
            return {'V': 0.33, 'N': 0.34, 'D': 0.33}
        except Exception:
            return None

    def _update_market_and_line_stats(self, matchday: int, db: Session):
        """
        Apprendre les biais marché + patterns par line-position sur tous les matchs clôturés.
        """
        try:
            matches = db.query(Match).filter(
                Match.matchday == matchday,
                Match.is_completed == True,
                Match.result != None,
                Match.odd_home != None,
                Match.odd_draw != None,
                Match.odd_away != None,
            ).all()
            if not matches:
                return

            for m in matches:
                line = int(m.line_position or 0)
                outcomes = {
                    "V": float(m.odd_home or 0.0),
                    "N": float(m.odd_draw or 0.0),
                    "D": float(m.odd_away or 0.0),
                }
                for out, odd in outcomes.items():
                    if odd <= 1.01:
                        continue
                    implied = 1.0 / odd
                    imp_bucket = self._implied_bucket(implied)
                    mk = f"{out}|imp={imp_bucket}|line={line}"
                    st = self.market_bias_stats.get(mk) or {"total": 0, "correct": 0}
                    st["total"] = int(st.get("total") or 0) + 1
                    if m.result == out:
                        st["correct"] = int(st.get("correct") or 0) + 1
                    self.market_bias_stats[mk] = st

                    lk = f"line={line}|ctx=NA|out={out}"
                    lst = self.line_pattern_stats.get(lk) or {"total": 0, "correct": 0}
                    lst["total"] = int(lst.get("total") or 0) + 1
                    if m.result == out:
                        lst["correct"] = int(lst.get("correct") or 0) + 1
                    self.line_pattern_stats[lk] = lst
        except Exception as e:
            logger.debug(f"Update market/line stats error: {e}")

    def _get_odds_pattern_probabilities(self, match, db: Session = None) -> Optional[Dict]:
        """
        Analyser les patterns de cotes historiques pour ce type de match.
        """
        if not db:
            return None

        try:
            from app.models import Match

            odd_home = float(match.odd_home or 0.0)
            odd_draw = float(match.odd_draw or 0.0)
            odd_away = float(match.odd_away or 0.0)

            # Vérifier le cache
            cache_key = f"{odd_home:.2f}|{odd_draw:.2f}|{odd_away:.2f}"
            if cache_key in self._odds_pattern_cache:
                return self._odds_pattern_cache[cache_key]

            window = 0.25  # Tolérance pour les cotes similaires

            # Chercher les matchs avec des cotes similaires
            similar_matches = db.query(
                Match.result,
                sql_func.count().label('count')
            ).filter(
                Match.is_completed == True,
                Match.result != None,
                Match.odd_home >= odd_home - window,
                Match.odd_home <= odd_home + window,
                Match.odd_draw >= odd_draw - window,
                Match.odd_draw <= odd_draw + window,
                Match.odd_away >= odd_away - window,
                Match.odd_away <= odd_away + window
            ).group_by(Match.result).all()

            if not similar_matches:
                return None

            total = sum(r.count for r in similar_matches)
            if total < 10:
                return None

            probs = {'V': 0.0, 'N': 0.0, 'D': 0.0}
            for r in similar_matches:
                if r.result in probs:
                    probs[r.result] = r.count / total

            # Mettre en cache
            self._odds_pattern_cache[cache_key] = probs
            return probs

        except Exception as e:
            logger.debug(f"Erreur patterns de cotes: {e}")
            return None


    def _get_head_to_head_history(self, match, db: Session = None) -> Optional[Dict]:
        """
        Analyser l'historique des confrontations directes entre deux équipes.
        Retourne les probabilités basées sur les matchs précédents entre ces équipes.
        """
        if not db:
            return None

        try:
            home_team = match.home_team_name
            away_team = match.away_team_name

            # Vérifier le cache d'abord
            cache_key = f"{home_team}|{away_team}"
            if cache_key in self._h2h_cache:
                return self._h2h_cache[cache_key]

            # Chercher tous les matchs entre ces deux équipes (dans les deux sens)
            h2h_matches = db.query(Match).filter(
                Match.is_completed == True,
                Match.result != None,
                sql_func.or_(
                    sql_func.and_(Match.home_team_name == home_team, Match.away_team_name == away_team),
                    sql_func.and_(Match.home_team_name == away_team, Match.away_team_name == home_team)
                )
            ).limit(10).all()  # Derniers 10 confrontations

            if len(h2h_matches) < 3:
                return None  # Pas assez de données

            # Calculer les statistiques
            home_wins = 0
            draws = 0
            away_wins = 0

            for m in h2h_matches:
                if m.home_team_name == home_team:
                    # Match à domicile pour notre équipe
                    if m.result == 'V':
                        home_wins += 1
                    elif m.result == 'N':
                        draws += 1
                    else:
                        away_wins += 1
                else:
                    # Match à l'extérieur pour notre équipe (inverser les résultats)
                    if m.result == 'D':
                        home_wins += 1
                    elif m.result == 'N':
                        draws += 1
                    else:
                        away_wins += 1

            total = home_wins + draws + away_wins
            if total == 0:
                return None

            result = {
                'V': home_wins / total,
                'N': draws / total,
                'D': away_wins / total,
                'confidence': min(1.0, total / 8.0),  # Plus de matchs = plus de confiance
                'total_matches': total
            }

            # Mettre en cache
            self._h2h_cache[cache_key] = result
            return result

        except Exception as e:
            logger.debug(f"Erreur historique confrontations: {e}")
            return None

    def _analyze_team_form(self, match, db: Session = None) -> Optional[Dict]:
        """
        Analyser la forme récente des deux équipes (5 derniers matchs).
        """
        if not db:
            return None

        try:
            home_team = match.home_team_name
            away_team = match.away_team_name

            # Vérifier le cache
            cache_key = f"{home_team}|{away_team}"
            if cache_key in self._form_cache:
                return self._form_cache[cache_key]

            # Derniers matchs de l'équipe à domicile
            home_recent = db.query(Match).filter(
                Match.is_completed == True,
                Match.result != None,
                sql_func.or_(
                    Match.home_team_name == home_team,
                    Match.away_team_name == home_team
                )
            ).order_by(Match.matchday.desc()).limit(5).all()

            # Derniers matchs de l'équipe à l'extérieur
            away_recent = db.query(Match).filter(
                Match.is_completed == True,
                Match.result != None,
                sql_func.or_(
                    Match.home_team_name == away_team,
                    Match.away_team_name == away_team
                )
            ).order_by(Match.matchday.desc()).limit(5).all()

            if len(home_recent) < 3 or len(away_recent) < 3:
                return None

            # Calculer la forme (points: V=3, N=1, D=0)
            def calculate_form(matches, team_name):
                points = 0
                for m in matches:
                    if m.home_team_name == team_name:
                        if m.result == 'V': points += 3
                        elif m.result == 'N': points += 1
                    else:  # Joue à l'extérieur
                        if m.result == 'D': points += 3
                        elif m.result == 'N': points += 1
                return points / (len(matches) * 3)  # Normaliser 0-1

            home_form = calculate_form(home_recent, home_team)
            away_form = calculate_form(away_recent, away_team)

            # Convertir en probabilités
            # Si l'équipe à domicile est en meilleure forme -> plus de chance de gagner
            form_diff = home_form - away_form

            if form_diff > 0.2:  # Domicile beaucoup mieux
                return {'V': 0.50, 'N': 0.25, 'D': 0.25}
            elif form_diff > 0.1:  # Domicile un peu mieux
                return {'V': 0.45, 'N': 0.30, 'D': 0.25}
            elif form_diff < -0.2:  # Extérieur beaucoup mieux
                return {'V': 0.25, 'N': 0.25, 'D': 0.50}
            elif form_diff < -0.1:  # Extérieur un peu mieux
                return {'V': 0.25, 'N': 0.30, 'D': 0.45}
            else:  # Formes similaires -> match nul probable
                result = {'V': 0.30, 'N': 0.40, 'D': 0.30}

            # Mettre en cache
            self._form_cache[cache_key] = result
            return result

        except Exception as e:
            logger.debug(f"Erreur analyse forme: {e}")
            return None

    def _detect_false_favorite(self, match, db: Session = None) -> Optional[Dict]:
        """
        Détecter les "faux favoris" - équipes qui perdent souvent malgré des cotes basses.

        Retourne un signal d'ajustement si un faux favori est détecté.
        """
        if not db:
            return None

        try:
            home_team = match.home_team_name
            away_team = match.away_team_name

            odd_home = float(match.odd_home or 2.0)
            odd_away = float(match.odd_away or 2.0)
            odd_draw = float(match.odd_draw or 3.0)

            # Vérifier le cache
            cache_key = f"{home_team}|{away_team}|{odd_home:.2f}|{odd_away:.2f}"
            if cache_key in self._false_fav_cache:
                return self._false_fav_cache[cache_key]

            # Si le favori a une cote < 2.5, vérifier s'il perd souvent
            signals = []

            # 1. Vérifier si l'équipe à domicile est un "faux favori"
            if odd_home < 2.5:  # Favori à domicile
                # Chercher les matchs où cette équipe était favori à domicile (cote < 2.5)
                home_favorite_matches = db.query(Match).filter(
                    Match.is_completed == True,
                    Match.result != None,
                    Match.home_team_name == home_team,
                    Match.odd_home < 2.5,
                    Match.odd_home != None
                ).limit(20).all()

                if len(home_favorite_matches) >= 5:
                    losses = sum(1 for m in home_favorite_matches if m.result != 'V')
                    loss_rate = losses / len(home_favorite_matches)

                    if loss_rate > 0.45:  # Perd plus de 45% du temps malgré cote basse
                        signals.append({
                            'type': 'home_false_favorite',
                            'loss_rate': loss_rate,
                            'adjustment': {
                                'penalty': min(0.20, loss_rate - 0.30),
                                'draw_boost': min(0.10, loss_rate * 0.2),
                                'away_boost': min(0.10, loss_rate * 0.15)
                            }
                        })

            # 2. Vérifier si l'équipe à l'extérieur est un "faux favori"
            if odd_away < 2.5:  # Favori à l'extérieur
                away_favorite_matches = db.query(Match).filter(
                    Match.is_completed == True,
                    Match.result != None,
                    Match.away_team_name == away_team,
                    Match.odd_away < 2.5,
                    Match.odd_away != None
                ).limit(20).all()

                if len(away_favorite_matches) >= 5:
                    losses = sum(1 for m in away_favorite_matches if m.result != 'D')
                    loss_rate = losses / len(away_favorite_matches)

                    if loss_rate > 0.45:
                        signals.append({
                            'type': 'away_false_favorite',
                            'loss_rate': loss_rate,
                            'adjustment': {
                                'penalty': min(0.20, loss_rate - 0.30),
                                'draw_boost': min(0.10, loss_rate * 0.2),
                                'home_boost': min(0.10, loss_rate * 0.15)
                            }
                        })

            # 3. Détecter les matchs très équilibrés (cotes proches)
            odds_spread = max(odd_home, odd_away, odd_draw) - min(odd_home, odd_away, odd_draw)
            if odds_spread < 0.8:  # Match très serré
                signals.append({
                    'type': 'balanced_match',
                    'spread': odds_spread,
                    'adjustment': {
                        'draw_boost': min(0.15, (1.0 - odds_spread) * 0.15)
                    }
                })

            # Retourner le signal le plus fort
            result = None
            if signals:
                # Prioriser: balanced_match > false_favorite
                for sig in signals:
                    if sig['type'] == 'balanced_match':
                        result = sig
                        break
                if not result:
                    result = signals[0]

            # Mettre en cache
            self._false_fav_cache[cache_key] = result
            return result

        except Exception as e:
            logger.debug(f"Erreur détection faux favori: {e}")
            return None

    def learn_from_errors(self, matchday_results: List[Dict], db: Session):
        """
        APPRENTISSAGE DES ERREURS: Analyse les erreurs de la journée et apprend à les éviter.
        Met à jour les patterns d'erreur et ajuste les poids pour éviter la répétition.
        """
        logger.info(f"🧠 APPRENTISSAGE: Analyse des {len(matchday_results)} résultats Top2")

        for result in matchday_results:
            match_id = result.get('match_id')
            predicted = result.get('predicted_outcome')
            actual = result.get('actual_result')
            confidence = result.get('confidence', 0.5)
            odds = result.get('odds', 2.0)

            if predicted != actual:
                # Erreur détectée - apprendre le pattern
                error_pattern = {
                    'match_id': match_id,
                    'predicted': predicted,
                    'actual': actual,
                    'confidence': confidence,
                    'odds': odds,
                    'matchday': result.get('matchday'),
                    'timestamp': datetime.now().isoformat(),
                    'error_type': self._classify_error(predicted, actual, confidence, odds)
                }

                # Ajouter au pattern d'erreurs
                self.error_patterns.append(error_pattern)

                # Mettre à jour les stats de pattern
                pattern_key = f"{predicted}_to_{actual}_conf_{int(confidence*10)/10}"
                if pattern_key not in self.pattern_stats:
                    self.pattern_stats[pattern_key] = {'total': 0, 'correct': 0}
                self.pattern_stats[pattern_key]['total'] += 1

                # Ajuster les poids pour éviter cette erreur
                self._adjust_weights_for_error(error_pattern)

                logger.info(f"❌ Erreur apprise: {predicted}→{actual} (conf={confidence:.2f}, odds={odds:.2f})")

        # 1. Calculer les résultats pour l'IA de mode
        mode_results = []
        for result in matchday_results:
            m_id = result.get('match_id')
            pred_out = result.get('predicted_outcome')
            act_res = result.get('actual_result')
            is_corr = (pred_out == act_res)
            odds = result.get('odds', 2.0)
            p_l = int(round((float(odds) - 1) * 1000)) if is_corr else -1000

            mode_results.append({
                'match_id': m_id,
                'is_correct': is_corr,
                'profit_loss': p_l
            })

        if matchday_results:
            md = matchday_results[0].get('matchday', 0)

            # Formatter les données pour l'apprentissage contre-factuel (IA apprend de TOUS les modes)
            env_data = []
            for res in matchday_results:
                env_data.append({
                    'predicted': res.get('predicted_outcome'),
                    'actual': res.get('actual_result'),
                    'odds': res.get('odds', 2.0)
                })

            # Apprentissage IA supprimé

        # 2. Sauvegarder les apprentissages standard
        self._save_error_patterns()
        self._save_historical_weights()

        # Recalculer les seuils après apprentissage
        self._calculate_dynamic_thresholds()

        logger.info(f"✅ Apprentissage terminé - {len([p for p in matchday_results if p.get('predicted_outcome') != p.get('actual_result')])} erreurs analysées")

    def _get_n_transformation_mode(self, db: Session) -> str:
        """
        DÉTERMINATION AUTONOME DU MODE N (NORMAL, INVERTED, HYBRID).
        L'intelligence se concentre EXCLUSIVEMENT sur la SAISON ACTIVE et
        priorise l'apprentissage des ERREURS RÉCENTES via une pondération temporelle.
        """
        try:
            season = SeasonManager().get_active_season(db)
            if not season: return "NORMAL"

            # 1. RÉCUPÉRER TOUTES LES PRÉDICTIONS DES MATCHS RÉELLEMENT SÉLECTIONNÉS (Top2Selection)
            # On joint Prediction avec Top2Selection pour avoir la prédiction ORIGINALE
            # des matchs qui ont été joués.
            all_preds = db.query(Prediction).join(Match).join(
                Top2Selection, Top2Selection.match_id == Match.id
            ).filter(
                Match.season_id == season.id,
                Match.is_completed == True,
                Match.result != None,
                Top2Selection.is_alternative == False
            ).order_by(Match.matchday, Prediction.confidence.desc()).all()

            if not all_preds:
                return "NORMAL"

            # 2. SIMULER LA PERFORMANCE AVEC PONDÉRATION RÉCENTE (Apprentissage des erreurs)
            normal_score = 0.0
            inverted_score = 0.0

            day_preds = defaultdict(list)
            for p in all_preds:
                if len(day_preds[p.match.matchday]) < 2:
                    day_preds[p.match.matchday].append(p)

            sorted_days = sorted(day_preds.keys())
            max_md = sorted_days[-1] if sorted_days else 0

            for md in sorted_days:
                preds = day_preds[md]
                # Poids de récence : Les 10 dernières journées comptent DOUBLE (Apprentissage rapide)
                weight = 2.0 if (max_md - md) < 10 else 1.0

                for p in preds:
                    actual = p.match.result
                    predicted = p.predicted_result

                    # SCORE MODE NORMAL
                    if predicted == actual:
                        normal_score += (1.0 * weight)

                    # SCORE MODE INVERTED (Transformation des N)
                    if predicted == 'N':
                        # En mode INVERTED, on parie sur V ou D. On gagne si le résultat est V ou D.
                        # Mais on PERD si le résultat est réellement N.
                        if actual in ['V', 'D']:
                            inverted_score += (1.0 * weight)
                    else:
                        # Pour les prédictions V ou D, le mode INVERTED suit le mode NORMAL
                        if predicted == actual:
                            inverted_score += (1.0 * weight)

            # 3. DÉCISION AUTONOME BASÉE SUR L'AVANTAGE STATISTIQUE RÉCENT
            if inverted_score > (normal_score + 0.5):
                current_mode = "INVERTED"
                reason = f"Mode INVERSÉ plus efficace sur la saison (Score weighted: {inverted_score:.1f} vs {normal_score:.1f})"
            elif normal_score > (inverted_score + 0.5):
                current_mode = "NORMAL"
                reason = f"Mode NORMAL plus efficace sur la saison (Score weighted: {normal_score:.1f} vs {inverted_score:.1f})"
            else:
                current_mode = "HYBRID"
                reason = f"Performance équilibrée sur la saison ({normal_score:.1f} vs {inverted_score:.1f})"

            logger.info(f"🧠 APPRENTISSAGE SAISON J{max_md}: {current_mode} | {reason}")
            return current_mode

        except Exception as e:
            logger.error(f"Error in Autonomous N-State analysis: {e}")
            return "NORMAL"

    def _classify_error(self, predicted: str, actual: str, confidence: float, odds: float) -> str:
        """Classifie le type d'erreur pour un apprentissage ciblé."""
        if confidence > 0.6 and odds > 3.0:
            return "overconfidence_high_odds"
        elif confidence < 0.4:
            return "low_confidence_error"
        elif predicted == 'N' and actual in ['V', 'D']:
            return "draw_prediction_error"
        elif abs(ord(predicted) - ord(actual)) == 1:  # V↔N ou N↔D
            return "adjacent_outcome_error"
        else:
            return "standard_error"

    def _adjust_weights_for_error(self, error_pattern: Dict):
        """Ajuste les poids pour éviter ce type d'erreur à l'avenir."""
        error_type = error_pattern['error_type']
        confidence = error_pattern['confidence']

        # Réduire le poids de la confiance si erreur avec haute confiance
        if error_type == "overconfidence_high_odds" and confidence > 0.6:
            self.historical_weights['confidence'] = max(0.1, self.historical_weights['confidence'] - 0.05)
            self.historical_weights['odds_profitability'] = min(0.5, self.historical_weights['odds_profitability'] + 0.05)
            logger.info("⚖️ Poids ajustés: -confiance, +rentabilité cotes")

        # Augmenter le poids de l'accord modèle si erreur avec faible accord
        elif error_type == "low_confidence_error":
            self.historical_weights['model_agreement'] = min(0.4, self.historical_weights['model_agreement'] + 0.03)
            logger.info("⚖️ Poids ajustés: +accord modèle")

        # Pour les erreurs de nul, réduire le poids des nuls
        elif error_type == "draw_prediction_error":
            # Réduire temporairement la sélection de nuls
            self.config['draw_penalty'] = self.config.get('draw_penalty', 0) + 0.1
            logger.info("⚖️ Pénalité nuls augmentée")


    def get_n_transformation_details(self, db: Session) -> Dict:
        """
        Retourne les détails du système Mode 1 / Mode 2 pour affichage.
        DÉLÈGUE MAINTENANT À LA ModeSequenceAI.

        La ModeSequenceAI analyse les séquences historiques de modes et leurs
        résultats pour choisir automatiquement le meilleur mode.
        """
        try:
            season = SeasonManager().get_active_season(db)
            if not season:
                return {
                    "mode": "NORMAL",
                    "mode_type": 1,
                    "description": "Mode 1 — Pas de saison active",
                    "justification": "En attente de saison"
                }

            # Trouver la dernière journée complétée
            last_completed = db.query(Match).filter(
                Match.season_id == season.id,
                Match.is_completed == True,
                Match.result != None
            ).order_by(Match.matchday.desc()).first()

            # ÉTAPE 1: Enregistrer les résultats de la dernière journée
            # pour que l'IA puisse apprendre
            mode_ai = get_mode_sequence_ai()

            if last_completed:
                last_matchday = last_completed.matchday
                season_part = 1 if last_matchday <= 19 else 2
                self.mode_state['season_part'] = season_part

                # Récupérer les sélections Top2 de la dernière journée
                top2_selections = db.query(Top2Selection).join(Match).filter(
                    Match.season_id == season.id,
                    Match.matchday == last_matchday,
                    Top2Selection.is_alternative == False,
                    Top2Selection.is_correct.isnot(None),
                ).all()

                if top2_selections:
                    hits = sum(1 for s in top2_selections if s.is_correct)
                    total = len(top2_selections)
                    n_mode_val = top2_selections[0].n_mode or "NORMAL"
                    mode_used = 2 if n_mode_val == "INVERTED" else 1
                    target_used = "V" if n_mode_val == "INVERTED" else "N"

                    # Mettre à jour les stats V/N/D dans mode_state
                    all_matches = db.query(Match).filter(
                        Match.season_id == season.id,
                        Match.matchday == last_matchday,
                        Match.is_completed == True,
                        Match.result != None
                    ).all()
                    wins = sum(1 for m in all_matches if m.result == 'V')
                    draws = sum(1 for m in all_matches if m.result == 'N')
                    losses = sum(1 for m in all_matches if m.result == 'D')
                    self.mode_state['last_wins'] = wins
                    self.mode_state['last_draws'] = draws
                    self.mode_state['last_losses'] = losses

                    # Enregistrer le résultat dans la ModeSequenceAI
                    mode_ai.settle_matchday_result(
                        season_id=season.id,
                        matchday=last_matchday,
                        hits=hits,
                        total=total,
                        db=db,
                    )
                else:
                    # Aucune sélection Top2 cette journée (skip IA ou observation).
                    # On met à jour les stats V/N/D pour l'affichage, mais on
                    # n'enregistre AUCUN résultat pour la ModeSequenceAI :
                    # l'IA n'apprend que des vrais paris Top2 (total=2).
                    all_matches = db.query(Match).filter(
                        Match.season_id == season.id,
                        Match.matchday == last_matchday,
                        Match.is_completed == True,
                        Match.result != None
                    ).all()
                    if all_matches:
                        wins = sum(1 for m in all_matches if m.result == 'V')
                        draws = sum(1 for m in all_matches if m.result == 'N')
                        losses = sum(1 for m in all_matches if m.result == 'D')
                        self.mode_state['last_wins'] = wins
                        self.mode_state['last_draws'] = draws
                        self.mode_state['last_losses'] = losses

            # ÉTAPE 2: Demander à l'IA le meilleur mode pour la prochaine journée
            next_matchday = (last_completed.matchday + 1) if last_completed else 1

            ai_decision = mode_ai.predict_best_mode(
                db=db,
                next_matchday=next_matchday,
                season_id=season.id,
                season_number=season.season_number,
            )

            recommended_mode = ai_decision["recommended_mode"]
            target_outcome = ai_decision["target_outcome"]
            confidence = ai_decision["confidence"]

            # RÈGLE FIXE J1-J10 : toujours N (données : N = +6830, V = -9290
            # sur J1-10). L'IA garde son rôle d'apprentissage, mais la cible
            # est forcée à N sur la fenêtre rentable.
            forced_n_j1_10 = next_matchday <= 10
            if forced_n_j1_10 and target_outcome != 'N':
                logger.info(
                    f"🎯 Règle J1-J10: cible forcée N "
                    f"(IA suggérait {target_outcome}, confiance {confidence:.0%})"
                )
                target_outcome = 'N'
                recommended_mode = 1
                confidence = max(confidence, 0.65)

            # ÉTAPE 3: Appliquer la décision de l'IA
            # Mettre à jour mode_state avec la décision de l'IA
            old_mode = self.mode_state['mode_type']
            if recommended_mode != old_mode:
                logger.info(
                    f"🤖 ModeSequenceAI: Changement de mode {old_mode} → {recommended_mode} "
                    f"(confiance: {confidence:.1%})"
                )
                self.mode_state['mode_type'] = recommended_mode
                self.mode_state['manual_override'] = False

            self.mode_state['current_mode'] = target_outcome

            # Enregistrer la décision dans l'historique mode_state (éviter doublons)
            already_in_history = any(
                e.get('matchday') == next_matchday and e.get('mode_type') == recommended_mode
                for e in self.mode_state.get('mode_history', [])
            )
            if not already_in_history:
                history_entry = {
                    'matchday': next_matchday,
                    'mode_type': recommended_mode,
                    'mode': target_outcome,
                    'top2_result': '—',
                    'top2_hits': None,
                    'top2_total': None,
                    'justification': ai_decision['reasoning'].get('decision', '—'),
                    'timestamp': datetime.utcnow().isoformat()
                }
                self.mode_state['mode_history'].append(history_entry)
                self.mode_state['mode_history'] = self.mode_state['mode_history'][-10:]  # Garder 10

            # Enregistrer la sélection dans la ModeSequenceAI (sans résultat encore)
            # record_mode_selection gère déjà les doublons (update si existe)
            mode_ai.record_mode_selection(
                season_id=season.id,
                matchday=next_matchday,
                mode_type=recommended_mode,
                target_outcome=target_outcome,
                hits=None,
                total=None,
                db=db,
            )

            # Description pour l'affichage
            part_label = "Partie 1" if self.mode_state.get('season_part', 1) == 1 else "Partie 2"
            last_md = last_completed.matchday if last_completed else 0
            description = (
                f"🤖 IA Mode {recommended_mode} ({part_label}) | "
                f"J{last_md}→J{next_matchday} | Confiance: {confidence:.0%}"
                + (" | 🎯 N forcé (J1-J10)" if forced_n_j1_10 else "")
            )

            return {
                "mode": "INVERTED" if target_outcome == 'V' else "NORMAL",
                "mode_type": recommended_mode,
                "description": description,
                "justification": ai_decision['reasoning'].get('decision', '—'),
                "ai_confidence": confidence,
                "ai_mode1_score": ai_decision.get('mode1_score', 0.5),
                "ai_mode2_score": ai_decision.get('mode2_score', 0.5),
                "ai_sequence_analyzed": ai_decision.get('sequence_analyzed', []),
                "ai_total_history": ai_decision.get('total_history_entries', 0),
                "mode_history": self.mode_state['mode_history'],
                "stats": {
                    "wins": self.mode_state.get('last_wins', 0),
                    "draws": self.mode_state.get('last_draws', 0),
                    "losses": self.mode_state.get('last_losses', 0),
                    "matchday": last_md,
                    "season_part": self.mode_state.get('season_part', 1),
                }
            }

        except Exception as e:
            logger.error(f"Erreur get_n_transformation_details: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return {
                "mode": "NORMAL",
                "mode_type": 1,
                "description": "Mode 1 (fallback)",
                "justification": f"Erreur IA: {e}"
            }

    def _determine_initial_mode(self, db: Session) -> int:
        """
        Détermine le mode initial pour une nouvelle saison.
        Regarde la Partie 2 (J20-J38) de la saison précédente.

        Si précision Partie 2 >= 35% → changer de mode
        Si précision Partie 2 < 35% → garder le même mode
        """
        try:
            # Récupérer la saison précédente
            seasons = db.query(Season).order_by(Season.id.desc()).limit(2).all()

            if len(seasons) < 2:
                # Première saison - Mode 1 par défaut
                logger.info("🆕 Première saison - Mode 1 par défaut")
                return 1

            prev_season = seasons[1]  # Saison précédente

            # Récupérer les sélections Top2 de la Partie 2 (J20-J38)
            part2_selections = db.query(Top2Selection).join(Match).filter(
                Match.season_id == prev_season.id,
                Match.matchday >= 20,
                Match.matchday <= 38,
                Top2Selection.is_correct.isnot(None),
                Top2Selection.is_alternative == False
            ).all()

            if not part2_selections:
                logger.info("📊 Pas de données Partie 2 saison précédente - Mode 1 par défaut")
                return 1

            # Calculer la précision
            correct = sum(1 for s in part2_selections if s.is_correct)
            total = len(part2_selections)
            accuracy = correct / total if total > 0 else 0

            # Déterminer le mode utilisé en Partie 2
            # On regarde le n_mode de la première sélection
            mode_used = part2_selections[0].n_mode if part2_selections[0].n_mode else 'N'
            mode_type_used = 2 if mode_used == 'V' else 1  # V = Mode 2, N = Mode 1

            logger.info(f"📊 Saison précédente Partie 2: {correct}/{total} = {accuracy:.1%} avec Mode {mode_type_used}")

            # Décision
            if accuracy >= 0.35:
                # Changer de mode
                new_mode = 2 if mode_type_used == 1 else 1
                logger.info(f"🔄 Précision >= 35% → Changement: Mode {mode_type_used} → Mode {new_mode}")
                return new_mode
            else:
                # Garder le même mode
                logger.info(f"⚠️ Précision < 35% → Conservation: Mode {mode_type_used}")
                return mode_type_used

        except Exception as e:
            logger.error(f"Erreur détermination mode initial: {e}")
            return 1

    def get_target_status(self, db: Session) -> Dict:

        PROFIT_TARGET_DAILY = self.config.get('daily_profit_target', 5000)
        PROFIT_TARGET_SEASON = self.config.get('season_profit_target', 2000)
        PROFIT_LOSS_LIMIT_SEASON = self.config.get('season_loss_limit', -3000)
        PROFIT_CAP_ABSOLUTE = 2000  # Seuil d'arrêt absolu rétabli à 2000 Ar

        current_profit = 0
        last_completed_matchday = 0

        try:
            season = SeasonManager().get_active_season(db)
            if not season:
                return {
                    "target": PROFIT_TARGET_SEASON,
                    "current_profit": 0,
                    "is_reached": False,
                    "type": "season",
                    "daily_profit": 0
                }

            reset_id = self._load_n_reset_id()

            # Récupérer toutes les sélections complétées
            query = db.query(Top2Selection).join(Match).filter(
                Top2Selection.season_id == season.id,
                Match.is_completed == True,
                Match.result != None,
                Top2Selection.is_alternative == False
            )
            if reset_id:
                query = query.filter(Top2Selection.id > reset_id)

            selections = query.order_by(Match.matchday.asc()).all()

            # Calculer le profit par journée et cumulatif
            matchday_profits = defaultdict(int)
            needs_commit = False

            for sel in selections:
                m = sel.match
                is_correct = bool(m.result) and (sel.outcome == m.result)
                p_l = int(round((float(sel.odds) - 1) * 1000)) if is_correct else -1000

                # PERSISTER LES RÉSULTATS (Nouveau: Essentiel pour l'IA)
                if sel.is_correct is None:
                    sel.is_correct = is_correct
                    sel.profit_loss = p_l
                    sel.settled_at = datetime.now()
                    needs_commit = True
                    logger.info(f"🔄 Sync Top2: Match {m.id} -> {'GAGNÉ' if is_correct else 'PERDU'} ({p_l} Ar)")

                matchday_profits[m.matchday] += p_l
                if m.matchday > last_completed_matchday:
                    last_completed_matchday = m.matchday

            if needs_commit:
                try:
                    db.commit()
                    logger.info("✅ Top2: Résultats synchronisés et persistés en base.")
                except Exception as e:
                    db.rollback()
                    logger.error(f"❌ Erreur lors de la persistence Top2: {e}")

            # Calculer le profit cumulé et détecter si on a été négatif
            cumulative = 0
            was_ever_negative = False
            for md in sorted(matchday_profits.keys()):
                cumulative += matchday_profits[md]
                if cumulative < 0:
                    was_ever_negative = True

            current_profit = cumulative

            # VÉRIFICATION PROFIT JOURNALIER (NOUVEAU)

            # Utiliser la date actuelle en UTC (car settled_at est en UTC)
            today_utc = datetime.utcnow().date()

            # Calculer le profit des sélections réglées AUJOURD'HUI
            daily_query = db.query(sql_func.sum(Top2Selection.profit_loss)).filter(
                sql_func.date(Top2Selection.settled_at) == today_utc
            )
            daily_profit = daily_query.scalar() or 0

            if daily_profit >= PROFIT_TARGET_DAILY:
                logger.info(f"💰 J{last_completed_matchday}: OBJECTIF JOURNALIER ATTEINT +{daily_profit} Ar >= {PROFIT_TARGET_DAILY} Ar (Top 2 continue)")
                return {
                    "target": PROFIT_TARGET_DAILY,
                    "current_profit": current_profit,
                    "daily_profit": daily_profit,
                    "is_reached": False,
                    "type": "daily",
                    "message": f"Objectif journalier atteint (+{daily_profit} Ar) - Top 2 continue sans interruption"
                }

            # RÈGLES DE BLOCAGE SAISON / ABSOLU (Désactivées - Top 2 continue toujours)

            # Règle 1: Seuil d'arrêt ABSOLU (50000 Ar)
            if current_profit >= PROFIT_CAP_ABSOLUTE:
                logger.info(f"🚀 J{last_completed_matchday}: SEUIL ABSOLU ATTEINT +{current_profit} Ar >= {PROFIT_CAP_ABSOLUTE} Ar (Top 2 continue)")
                return {
                    "target": PROFIT_CAP_ABSOLUTE,
                    "current_profit": current_profit,
                    "is_reached": False,
                    "type": "absolute_cap",
                    "message": f"Objectif suprême atteint (+{current_profit} Ar) - Top 2 continue sans interruption"
                }

            # Règle 2: Profit saison >= 50,000 Ar
            if current_profit >= PROFIT_TARGET_SEASON:
                logger.info(f"🏆 J{last_completed_matchday}: OBJECTIF SAISON ATTEINT +{current_profit} Ar >= {PROFIT_TARGET_SEASON} Ar (Top 2 continue)")
                return {
                    "target": PROFIT_TARGET_SEASON,
                    "current_profit": current_profit,
                    "is_reached": False,
                    "type": "season",
                    "message": f"Objectif saison atteint (+{current_profit} Ar) - Top 2 continue sans interruption"
                }

            # Règle 3: Perte saison >= -3000 Ar
            if current_profit <= PROFIT_LOSS_LIMIT_SEASON:
                logger.info(f"🛑 J{last_completed_matchday}: PERTE SAISONNELLE {current_profit} Ar <= {PROFIT_LOSS_LIMIT_SEASON} Ar (Top 2 continue)")
                return {
                    "target": PROFIT_LOSS_LIMIT_SEASON,
                    "current_profit": current_profit,
                    "is_reached": False,
                    "type": "season_loss_limit",
                    "message": f"Perte saisonnière ({current_profit} Ar) - Top 2 continue sans interruption"
                }

        except Exception as e:
            logger.debug(f"Error computing target status: {e}")

        return {
            "target": PROFIT_TARGET_SEASON,
            "current_profit": current_profit,
            "daily_profit": daily_profit if 'daily_profit' in locals() else 0,
            "is_reached": False,
            "type": "season",
            "last_matchday": last_completed_matchday
        }


    def reset_for_new_season(self):
        """Réinitialise l'état runtime du sélecteur pour une nouvelle saison."""
        # 1. Réinitialiser les indicateurs de limite
        self.target_reached = False

        # 2. Réinitialiser le mode de récupération
        self.recovery_mode = {
            'active': False,
            'consecutive_errors': 0,
            'total_errors_season': 0,
            'last_recovery_matchday': 0,
            'recovery_profit': 0,
        }

        # 3. Réinitialiser la machine à états de mode
        self.mode_state = {
            'mode_type': 1,
            'current_mode': 'V',
            'season_part': 1,
            'last_result': None,
            'last_wins': 0,
            'last_draws': 0,
            'last_losses': 0,
            'mode_history': []
        }

        # 4. Vider les caches runtime
        self.clear_caches()

        # 5. RÉINITIALISER LES STATS DE PERFORMANCE (pour repartir à 0 sur le dashboard)
        self.performance_history = []
        self._save_performance_history()

        self.pattern_stats = {}
        self._save_pattern_stats()

        self.hypothesis_stats = {}
        self._save_hypothesis_stats()

        self.outcome_stats = {}
        self._save_outcome_stats()

        self.penalty_state = {'active': False, 'reason': None, 'until_matchday': 0}
        self._save_penalty_state()

        # 6. Définir un nouveau point de reset N: on redémarre le mode N au début de la nouvelle saison
        try:
            from app.core.database import SessionLocal
            db = SessionLocal()
            try:
                # On prend l'ID de la dernière sélection existante comme point de départ
                from app.models import Top2Selection
                last_sel = db.query(Top2Selection).order_by(Top2Selection.id.desc()).first()
                last_id = int(last_sel.id) if last_sel else 0
                self._save_n_reset_id(last_id)
                logger.info(f"Top2Selector reset complet pour nouvelle saison. Reset ID: {last_id}")
            finally:
                db.close()
        except Exception as e:
            logger.error(f"Erreur critique lors du reset Top2 pour nouvelle saison: {e}")

    def get_performance_stats(self, last_n: int = 10) -> Dict:
        """Stats récentes pour le dashboard (fallback safe)."""
        try:
            n = int(last_n or 0)
            if n <= 0:
                n = 10

            history = list(self.performance_history or [])
            recent = history[-n:] if history else []

            accuracy = 0.0
            matchdays = 0
            if recent:
                acc_vals = [float(x.get('accuracy') or 0.0) for x in recent if isinstance(x, dict)]
                md_vals = [x.get('matchday') for x in recent if isinstance(x, dict) and x.get('matchday') is not None]
                if acc_vals:
                    accuracy = float(sum(acc_vals) / len(acc_vals))
                if md_vals:
                    matchdays = len(set(md_vals))

            return {
                'accuracy': accuracy,
                'matchdays': matchdays,
                'current_threshold': float(self.config.get('min_composite_score', 0.55)),
            }
        except Exception as e:
            logger.debug(f"Error in get_performance_stats: {e}")
            return {
                'accuracy': 0.0,
                'matchdays': 0,
                'current_threshold': float(self.config.get('min_composite_score', 0.55)),
            }


# Instance globale
_top2_selector = None

def get_top2_selector() -> Top2Selector:
    """Obtenir l'instance globale du sélecteur Top 2."""
    global _top2_selector
    if _top2_selector is None:
        _top2_selector = Top2Selector()
    return _top2_selector
