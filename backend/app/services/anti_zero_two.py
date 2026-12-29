"""
Anti-Zero-Two System - Prévient les 0/2 consécutifs dans Top 2

PROBLÈME IDENTIFIÉ:
- Quand Top 2 obtient 0/2, le système continue à échouer consécutivement
- L'IA ne change pas de stratégie après un échec
- Résultat: séries de 0/2 qui s'enchaînent

SOLUTION:
1. Historique des résultats Top 2 par journée
2. Détection des 0/2 consécutifs
3. Stratégies alternatives dynamiques après 0/2
4. Option de masquage de Top 2 si risque trop élevé

STRATÉGIES ALTERNATIVES:
- STRATEGY_NORMAL: Comportement standard
- STRATEGY_INVERTED: Inverser les prédictions (si ML prédit V, choisir D ou N)
- STRATEGY_SAFE: Choisir uniquement les favoris (cotes < 2.0)
- STRATEGY_OPPOSITE: Choisir l'opposé du résultat prédit
- STRATEGY_HIDE: Ne pas afficher Top 2
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple
from datetime import datetime
from loguru import logger
from sqlalchemy.orm import Session


class AntiZeroTwoSystem:
    """
    Système intelligent pour éviter les 0/2 consécutifs.

    Fonctionnalités:
    - Historique des résultats Top 2
    - Détection de patterns d'échec
    - Changement de stratégie automatique
    - Masquage de Top 2 si nécessaire
    """

    # Stratégies disponibles
    STRATEGY_NORMAL = "normal"
    STRATEGY_INVERTED = "inverted"  # Inverser les prédictions
    STRATEGY_SAFE = "safe"          # Favoris uniquement
    STRATEGY_OPPOSITE = "opposite"  # Opposé du prédit
    STRATEGY_CONTRARIAN = "contrarian"  # Contre le marché
    STRATEGY_HIDE = "hide"          # Masquer Top 2

    # Seuils
    MAX_CONSECUTIVE_ZERO_TWO = 2    # Après 2x 0/2 consécutifs, changer de stratégie
    MAX_ZERO_TWO_IN_WINDOW = 3      # Max 3x 0/2 dans une fenêtre de 5 journées
    WINDOW_SIZE = 5                 # Fenêtre d'analyse

    def __init__(self):
        # Charger l'historique
        self.history = self._load_history()
        self.current_strategy = self.STRATEGY_NORMAL
        self.strategy_reason = ""
        self.consecutive_zero_two = 0
        self.total_zero_two_in_window = 0

        # État
        self.is_active = True
        self.hide_top2 = False
        self.warning_message = ""

        # Calculer l'état initial
        self._calculate_state()

        logger.info(f"Anti-Zero-Two System initialisé")
        logger.info(f"  Stratégie actuelle: {self.current_strategy}")
        logger.info(f"  0/2 consécutifs: {self.consecutive_zero_two}")

    def _load_history(self) -> List[Dict]:
        """Charger l'historique des résultats Top 2."""
        try:
            state_path = Path("data/engine_state/anti_zero_two_history.json")
            if state_path.exists():
                with open(state_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.debug(f"Pas d'historique anti-0/2: {e}")
        return []

    def _save_history(self):
        """Sauvegarder l'historique."""
        try:
            state_path = Path("data/engine_state/anti_zero_two_history.json")
            state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(state_path, 'w') as f:
                json.dump(self.history[-100:], f, indent=2)  # Garder 100 dernières journées
        except Exception as e:
            logger.warning(f"Erreur sauvegarde historique anti-0/2: {e}")

    def _calculate_state(self):
        """Calculer l'état actuel du système."""
        if not self.history:
            self.consecutive_zero_two = 0
            self.total_zero_two_in_window = 0
            self.current_strategy = self.STRATEGY_NORMAL
            return

        # Calculer les 0/2 consécutifs
        self.consecutive_zero_two = 0
        for entry in reversed(self.history):
            if entry.get('result') == '0/2':
                self.consecutive_zero_two += 1
            else:
                break

        # Calculer les 0/2 dans la fenêtre
        recent = self.history[-self.WINDOW_SIZE:] if len(self.history) >= self.WINDOW_SIZE else self.history
        self.total_zero_two_in_window = sum(1 for e in recent if e.get('result') == '0/2')

        # Déterminer la stratégie
        self._determine_strategy()

    def _determine_strategy(self):
        """Déterminer la stratégie à utiliser."""
        prev_strategy = self.current_strategy

        # Cas 1: 0/2 consécutifs >= 2 -> Stratégie radicale
        if self.consecutive_zero_two >= 2:
            self.current_strategy = self.STRATEGY_OPPOSITE
            self.strategy_reason = f"2x 0/2 consécutifs détectés - Inversion des prédictions"
            self.hide_top2 = False
            logger.warning(f"⚠️ ANTI-0/2: {self.strategy_reason}")

        # Cas 2: 3x 0/2 dans les 5 dernières journées -> Stratégie contrarian
        elif self.total_zero_two_in_window >= 3:
            self.current_strategy = self.STRATEGY_CONTRARIAN
            self.strategy_reason = f"3x 0/2 dans les {self.WINDOW_SIZE} dernières journées - Contre le marché"
            self.hide_top2 = False
            logger.warning(f"⚠️ ANTI-0/2: {self.strategy_reason}")

        # Cas 3: 1x 0/2 consécutif -> Stratégie safe
        elif self.consecutive_zero_two >= 1:
            self.current_strategy = self.STRATEGY_SAFE
            self.strategy_reason = f"1x 0/2 consécutif - Sélection de favoris"
            self.hide_top2 = False
            logger.info(f"ℹ️ ANTI-0/2: {self.strategy_reason}")

        # Cas 4: 3x 0/2 consécutifs -> Masquer Top 2
        elif self.consecutive_zero_two >= 3:
            self.current_strategy = self.STRATEGY_HIDE
            self.strategy_reason = f"3x 0/2 consécutifs - Top 2 masqué"
            self.hide_top2 = True
            logger.error(f"� ANTI-0/2: {self.strategy_reason}")

        # Cas normal: Retour à la normale
        else:
            self.current_strategy = self.STRATEGY_NORMAL
            self.strategy_reason = ""
            self.hide_top2 = False

        if prev_strategy != self.current_strategy:
            logger.info(f"ANTI-0/2: Changement de stratégie {prev_strategy} -> {self.current_strategy}")

    def record_result(self, matchday: int, correct: int, total: int,
                      predictions: List[Dict] = None):
        """
        Enregistrer le résultat d'une journée Top 2.

        Args:
            matchday: Numéro de la journée
            correct: Nombre de prédictions correctes
            total: Nombre total de prédictions (normalement 2)
            predictions: Détails des prédictions (optionnel)
        """
        result = f"{correct}/{total}"

        entry = {
            'matchday': matchday,
            'date': datetime.now().isoformat(),
            'result': result,
            'correct': correct,
            'total': total,
            'predictions': predictions or [],
            'strategy_used': self.current_strategy,
        }

        self.history.append(entry)
        self._save_history()

        # Recalculer l'état
        self._calculate_state()

        # Log
        if result == '0/2':
            logger.warning(f"⚠️ ANTI-0/2: J{matchday} = {result} (consécutifs: {self.consecutive_zero_two})")
        elif result == '2/2':
            logger.info(f"✅ ANTI-0/2: J{matchday} = {result} - Réinitialisation")
            # Réinitialiser partiellement après un 2/2
            self.consecutive_zero_two = 0
            if self.current_strategy != self.STRATEGY_NORMAL:
                self.current_strategy = self.STRATEGY_NORMAL
                self.strategy_reason = "Réinitialisé après 2/2"
        elif result == '1/2':
            logger.info(f"ℹ️ ANTI-0/2: J{matchday} = {result}")
            # 1/2 réduit le compteur de consécutifs
            self.consecutive_zero_two = max(0, self.consecutive_zero_two - 1)

    def apply_strategy(self, candidates: List[Dict], db: Session = None) -> Tuple[List[Dict], str, bool]:
        """
        Appliquer la stratégie actuelle aux candidats Top 2.

        Args:
            candidates: Liste des candidats Top 2
            db: Session base de données

        Returns:
            Tuple: (candidates_modifiés, raison, doit_masquer)
        """
        if not candidates:
            return candidates, "Aucun candidat", self.hide_top2

        # Si on doit masquer Top 2
        if self.hide_top2:
            return [], self.strategy_reason, True

        # Appliquer la stratégie
        if self.current_strategy == self.STRATEGY_NORMAL:
            return candidates, "", False

        elif self.current_strategy == self.STRATEGY_OPPOSITE:
            return self._apply_opposite_strategy(candidates, db)

        elif self.current_strategy == self.STRATEGY_SAFE:
            return self._apply_safe_strategy(candidates, db)

        elif self.current_strategy == self.STRATEGY_INVERTED:
            return self._apply_inverted_strategy(candidates, db)

        elif self.current_strategy == self.STRATEGY_CONTRARIAN:
            return self._apply_contrarian_strategy(candidates, db)

        return candidates, "", False

    def _apply_opposite_strategy(self, candidates: List[Dict], db: Session) -> Tuple[List[Dict], str, bool]:
        """
        Stratégie OPPOSITE: Choisir l'opposé du résultat prédit.

        Si ML prédit V -> Choisir D
        Si ML prédit D -> Choisir V
        Si ML prédit N -> Choisir le favori (V ou D avec cote la plus basse)
        """
        logger.info("ANTI-0/2: Application stratégie OPPOSITE")

        modified = []
        for cand in candidates:
            match = cand.get('match')
            if not match:
                continue

            original_outcome = cand.get('ml_outcome', 'V')

            # Déterminer l'opposé
            if original_outcome == 'V':
                opposite_outcome = 'D'
                opposite_odds = float(match.odd_away or 0)
            elif original_outcome == 'D':
                opposite_outcome = 'V'
                opposite_odds = float(match.odd_home or 0)
            else:  # N
                # Choisir le favori (cote la plus basse entre V et D)
                home_odds = float(match.odd_home or 0)
                away_odds = float(match.odd_away or 0)
                if home_odds <= away_odds and home_odds >= 2.0:
                    opposite_outcome = 'V'
                    opposite_odds = home_odds
                elif away_odds >= 2.0:
                    opposite_outcome = 'D'
                    opposite_odds = away_odds
                else:
                    opposite_outcome = 'V'
                    opposite_odds = home_odds

            # Créer le candidat modifié
            modified_cand = dict(cand)
            modified_cand['ml_outcome'] = opposite_outcome
            modified_cand['odds'] = opposite_odds
            modified_cand['original_outcome'] = original_outcome
            modified_cand['strategy_applied'] = self.STRATEGY_OPPOSITE
            modified_cand['strategy_reason'] = f"Inversé: {original_outcome} -> {opposite_outcome}"

            modified.append(modified_cand)
            logger.info(f"  OPPOSITE: {match.home_team_name} vs {match.away_team_name} | {original_outcome} -> {opposite_outcome} @ {opposite_odds:.2f}")

        return modified, self.strategy_reason, False

    def _apply_safe_strategy(self, candidates: List[Dict], db: Session) -> Tuple[List[Dict], str, bool]:
        """
        Stratégie SAFE: Choisir uniquement les favoris (cotes < 2.5).

        Si pas assez de favoris, élargir progressivement.
        """
        logger.info("ANTI-0/2: Application stratégie SAFE")

        # Chercher des matchs avec des favoris (cotes < 2.5)
        safe_candidates = []

        for cand in candidates:
            match = cand.get('match')
            if not match:
                continue

            home_odds = float(match.odd_home or 0)
            away_odds = float(match.odd_away or 0)
            draw_odds = float(match.odd_draw or 0)

            # Identifier le favori
            min_odds = min(home_odds, away_odds, draw_odds)

            if min_odds < 2.5:  # Favori identifié
                if home_odds == min_odds:
                    safe_outcome = 'V'
                    safe_odds = home_odds
                elif away_odds == min_odds:
                    safe_outcome = 'D'
                    safe_odds = away_odds
                else:
                    safe_outcome = 'N'
                    safe_odds = draw_odds

                modified_cand = dict(cand)
                modified_cand['ml_outcome'] = safe_outcome
                modified_cand['odds'] = safe_odds
                modified_cand['strategy_applied'] = self.STRATEGY_SAFE
                modified_cand['strategy_reason'] = f"Favori sélectionné: {safe_outcome} @ {safe_odds:.2f}"

                safe_candidates.append(modified_cand)
                logger.info(f"  SAFE: {match.home_team_name} vs {match.away_team_name} | Favori: {safe_outcome} @ {safe_odds:.2f}")

        # Si pas assez de favoris, prendre les plus basses cotes disponibles
        if len(safe_candidates) < 2:
            logger.warning(f"  SAFE: Seulement {len(safe_candidates)} favori(s) - Extension")

            # Trier par cote minimale
            sorted_candidates = sorted(candidates, key=lambda c: min(
                float(c.get('match').odd_home or 99),
                float(c.get('match').odd_away or 99),
                float(c.get('match').odd_draw or 99)
            ))

            for cand in sorted_candidates:
                if len(safe_candidates) >= 2:
                    break
                if cand not in safe_candidates:
                    match = cand.get('match')
                    home_odds = float(match.odd_home or 0)
                    away_odds = float(match.odd_away or 0)
                    draw_odds = float(match.odd_draw or 0)

                    min_odds = min(home_odds, away_odds, draw_odds)

                    if home_odds == min_odds:
                        safe_outcome = 'V'
                    elif away_odds == min_odds:
                        safe_outcome = 'D'
                    else:
                        safe_outcome = 'N'

                    modified_cand = dict(cand)
                    modified_cand['ml_outcome'] = safe_outcome
                    modified_cand['odds'] = min_odds
                    modified_cand['strategy_applied'] = self.STRATEGY_SAFE

                    safe_candidates.append(modified_cand)

        return safe_candidates[:2], self.strategy_reason, False

    def _apply_inverted_strategy(self, candidates: List[Dict], db: Session) -> Tuple[List[Dict], str, bool]:
        """
        Stratégie INVERTED: Inverser complètement les prédictions.

        Choisir les résultats avec les cotes les plus élevées (les outsiders).
        """
        logger.info("ANTI-0/2: Application stratégie INVERTED")

        modified = []

        for cand in candidates:
            match = cand.get('match')
            if not match:
                continue

            home_odds = float(match.odd_home or 0)
            away_odds = float(match.odd_away or 0)
            draw_odds = float(match.odd_draw or 0)

            # Choisir la cote la plus élevée (l'outsider)
            max_odds = max(home_odds, away_odds, draw_odds)

            if home_odds == max_odds:
                inverted_outcome = 'V'
            elif away_odds == max_odds:
                inverted_outcome = 'D'
            else:
                inverted_outcome = 'N'

            modified_cand = dict(cand)
            modified_cand['ml_outcome'] = inverted_outcome
            modified_cand['odds'] = max_odds
            modified_cand['strategy_applied'] = self.STRATEGY_INVERTED
            modified_cand['strategy_reason'] = f"Outsider sélectionné: {inverted_outcome} @ {max_odds:.2f}"

            modified.append(modified_cand)
            logger.info(f"  INVERTED: {match.home_team_name} vs {match.away_team_name} | Outsider: {inverted_outcome} @ {max_odds:.2f}")

        return modified, self.strategy_reason, False

    def _apply_contrarian_strategy(self, candidates: List[Dict], db: Session) -> Tuple[List[Dict], str, bool]:
        """
        Stratégie CONTRARIAN: Contre le marché.

        Identifier où le marché est le plus concentré et parier contre.
        """
        logger.info("ANTI-0/2: Application stratégie CONTRARIAN")

        modified = []

        for cand in candidates:
            match = cand.get('match')
            if not match:
                continue

            home_odds = float(match.odd_home or 0)
            away_odds = float(match.odd_away or 0)
            draw_odds = float(match.odd_draw or 0)

            # Calculer les probabilités implicites
            total_implied = (1/home_odds + 1/away_odds + 1/draw_odds) if home_odds and away_odds and draw_odds else 1.1
            home_prob = (1/home_odds) / total_implied if home_odds else 0.33
            away_prob = (1/away_odds) / total_implied if away_odds else 0.33
            draw_prob = (1/draw_odds) / total_implied if draw_odds else 0.33

            # Identifier le favori du marché
            market_favorite = max(home_prob, away_prob, draw_prob)

            # Parier CONTRE le favori (choisir le moins probable selon le marché)
            if home_prob == market_favorite:
                # Le marché favorise V -> parier contre (D ou N avec meilleure cote)
                if away_odds >= draw_odds:
                    contrarian_outcome = 'D'
                    contrarian_odds = away_odds
                else:
                    contrarian_outcome = 'N'
                    contrarian_odds = draw_odds
            elif away_prob == market_favorite:
                # Le marché favorise D -> parier contre
                if home_odds >= draw_odds:
                    contrarian_outcome = 'V'
                    contrarian_odds = home_odds
                else:
                    contrarian_outcome = 'N'
                    contrarian_odds = draw_odds
            else:
                # Le marché favorise N -> parier contre
                if home_odds >= away_odds:
                    contrarian_outcome = 'V'
                    contrarian_odds = home_odds
                else:
                    contrarian_outcome = 'D'
                    contrarian_odds = away_odds

            modified_cand = dict(cand)
            modified_cand['ml_outcome'] = contrarian_outcome
            modified_cand['odds'] = contrarian_odds
            modified_cand['strategy_applied'] = self.STRATEGY_CONTRARIAN
            modified_cand['strategy_reason'] = f"Contrarian: contre le marché -> {contrarian_outcome} @ {contrarian_odds:.2f}"

            modified.append(modified_cand)
            logger.info(f"  CONTRARIAN: {match.home_team_name} vs {match.away_team_name} | Contre marché: {contrarian_outcome} @ {contrarian_odds:.2f}")

        return modified, self.strategy_reason, False

    def get_status(self) -> Dict:
        """Obtenir le statut actuel du système."""
        return {
            'is_active': self.is_active,
            'current_strategy': self.current_strategy,
            'strategy_reason': self.strategy_reason,
            'consecutive_zero_two': self.consecutive_zero_two,
            'total_zero_two_in_window': self.total_zero_two_in_window,
            'hide_top2': self.hide_top2,
            'warning_message': self.warning_message,
            'history_size': len(self.history),
        }

    def get_statistics(self) -> Dict:
        """Obtenir les statistiques globales."""
        if not self.history:
            return {
                'total_matchdays': 0,
                'zero_two_count': 0,
                'one_two_count': 0,
                'two_two_count': 0,
                'zero_two_rate': 0,
            }

        total = len(self.history)
        zero_two = sum(1 for e in self.history if e.get('result') == '0/2')
        one_two = sum(1 for e in self.history if e.get('result') == '1/2')
        two_two = sum(1 for e in self.history if e.get('result') == '2/2')

        return {
            'total_matchdays': total,
            'zero_two_count': zero_two,
            'one_two_count': one_two,
            'two_two_count': two_two,
            'zero_two_rate': zero_two / total if total > 0 else 0,
            'success_rate': (one_two + 2*two_two) / (2*total) if total > 0 else 0,
        }

    def reset(self):
        """Réinitialise les indicateurs runtime sans supprimer l'historique."""
        self.consecutive_zero_two = 0
        self.current_strategy = self.STRATEGY_NORMAL
        self.strategy_reason = ""
        self.hide_top2 = False
        self.warning_message = ""
        logger.info("ANTI-0/2: Système réinitialisé (runtime)")

    def reset_for_new_season(self):
        """Réinitialisation complète pour une nouvelle saison (supprime l'historique)."""
        self.history = []
        self._save_history()
        self.consecutive_zero_two = 0
        self.total_zero_two_in_window = 0
        self.current_strategy = self.STRATEGY_NORMAL
        self.strategy_reason = ""
        self.hide_top2 = False
        self.warning_message = ""
        logger.info("ANTI-0/2: Reset complet effectué pour la nouvelle saison")

    def force_strategy(self, strategy: str, reason: str = ""):
        """Forcer une stratégie spécifique."""
        if strategy in [self.STRATEGY_NORMAL, self.STRATEGY_OPPOSITE,
                       self.STRATEGY_SAFE, self.STRATEGY_INVERTED,
                       self.STRATEGY_CONTRARIAN, self.STRATEGY_HIDE]:
            self.current_strategy = strategy
            self.strategy_reason = reason or f"Stratégie forcée: {strategy}"
            logger.info(f"ANTI-0/2: Stratégie forcée -> {strategy}")


# Instance globale
_anti_zero_two = None

def get_anti_zero_two() -> AntiZeroTwoSystem:
    """Obtenir l'instance globale du système anti-0/2."""
    global _anti_zero_two
    if _anti_zero_two is None:
        _anti_zero_two = AntiZeroTwoSystem()
    return _anti_zero_two
