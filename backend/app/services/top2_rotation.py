"""
Système de Rotation Top 2 - Alterne entre Top 2 IA et Alternative

LOGIQUE:
- Top 2 IA: Les 2 meilleurs matchs selon le score ML (rangs 1-2)
- Alternative: Les 2 meilleurs matchs suivants (rangs 3-4)

ROTATION AUTOMATIQUE:
- Si Top 2 IA fait 0/2 → basculer vers Alternative
- Si Alternative fait 0/2 → revenir vers Top 2 IA
- Continue en alternance
"""

import json
from pathlib import Path
from typing import Dict, List
from datetime import datetime
from loguru import logger
from sqlalchemy.orm import Session
from sqlalchemy import and_, func


class Top2RotationSystem:
    """
    Gère la rotation entre Top 2 IA et Alternative basée sur les résultats 0/2.
    """

    # États possibles
    STATE_TOP2_IA = "top2_ia"       # Utiliser les rangs 1-2
    STATE_ALTERNATIVE = "alternative"  # Utiliser les rangs 3-4

    def __init__(self):
        self.state_path = Path("data/engine_state/top2_rotation_state.json")
        self.state = self._load_state()

        logger.info(f"Top2Rotation initialisé: état={self.state['current_state']}, "
                   f"switches={self.state['total_switches']}")

    def _load_state(self) -> Dict:
        """Charger l'état de rotation depuis le fichier."""
        try:
            if self.state_path.exists():
                with open(self.state_path, 'r') as f:
                    return json.load(f)
        except Exception as e:
            logger.debug(f"Erreur chargement état rotation: {e}")

        # État par défaut
        return {
            'current_state': self.STATE_TOP2_IA,
            'last_matchday': None,
            'last_result': None,
            'consecutive_zero_two': 0,
            'total_switches': 0,
            'history': [],
            'top2_ia_zero_two_count': 0,
            'alternative_zero_two_count': 0,
        }

    def _save_state(self):
        """Sauvegarder l'état de rotation."""
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.state_path, 'w') as f:
                json.dump(self.state, f, indent=2)
        except Exception as e:
            logger.warning(f"Erreur sauvegarde état rotation: {e}")

    def get_current_state(self) -> str:
        """Retourne l'état actuel: 'top2_ia' ou 'alternative'."""
        return self.state['current_state']

    def is_using_alternative(self) -> bool:
        """Retourne True si on utilise l'alternative (rangs 3-4)."""
        return self.state['current_state'] == self.STATE_ALTERNATIVE

    def record_result(self, matchday: int, correct: int, total: int,
                      state_used: str = None) -> Dict:
        """
        Enregistrer le résultat d'une journée et potentiellement basculer.

        Args:
            matchday: Numéro de la journée
            correct: Nombre de prédictions correctes (0, 1, ou 2)
            total: Nombre total de prédictions (normalement 2)
            state_used: État utilisé pour cette journée ('top2_ia' ou 'alternative')

        Returns:
            Dict avec le nouvel état et info sur le switch
        """
        result = f"{correct}/{total}"
        current_state = state_used or self.state['current_state']

        # Enregistrer dans l'historique
        entry = {
            'matchday': matchday,
            'date': datetime.now().isoformat(),
            'result': result,
            'correct': correct,
            'state_used': current_state,
            'switched_after': False,
        }

        switched = False
        new_state = current_state
        reason = ""

        # Si 0/2 → basculer vers l'autre état
        if correct == 0:
            self.state['consecutive_zero_two'] += 1

            if current_state == self.STATE_TOP2_IA:
                self.state['top2_ia_zero_two_count'] += 1
                # Basculer vers Alternative
                new_state = self.STATE_ALTERNATIVE
                reason = "Top 2 IA a fait 0/2 → bascule vers Alternative (rangs 3-4)"
                switched = True
            else:
                self.state['alternative_zero_two_count'] += 1
                # Basculer vers Top 2 IA
                new_state = self.STATE_TOP2_IA
                reason = "Alternative a fait 0/2 → bascule vers Top 2 IA (rangs 1-2)"
                switched = True

            if switched:
                self.state['total_switches'] += 1
                entry['switched_after'] = True
                logger.warning(f"🔄 ROTATION: {reason}")
        else:
            # Réinitialiser le compteur de 0/2 consécutifs
            self.state['consecutive_zero_two'] = 0

        # Mettre à jour l'état
        self.state['current_state'] = new_state
        self.state['last_matchday'] = matchday
        self.state['last_result'] = result

        # Ajouter à l'historique (garder les 50 derniers)
        self.state['history'].append(entry)
        self.state['history'] = self.state['history'][-50:]

        self._save_state()

        return {
            'switched': switched,
            'previous_state': current_state,
            'new_state': new_state,
            'reason': reason,
            'consecutive_zero_two': self.state['consecutive_zero_two'],
        }

    def get_status(self) -> Dict:
        """Obtenir le statut complet du système de rotation."""
        return {
            'current_state': self.state['current_state'],
            'is_using_alternative': self.is_using_alternative(),
            'consecutive_zero_two': self.state['consecutive_zero_two'],
            'total_switches': self.state['total_switches'],
            'last_matchday': self.state['last_matchday'],
            'last_result': self.state['last_result'],
            'top2_ia_zero_two_count': self.state['top2_ia_zero_two_count'],
            'alternative_zero_two_count': self.state['alternative_zero_two_count'],
            'history_size': len(self.state['history']),
        }

    def get_recent_history(self, n: int = 10) -> List[Dict]:
        """Obtenir les N derniers résultats."""
        return self.state['history'][-n:] if self.state['history'] else []

    def reset(self):
        """Réinitialiser le système de rotation."""
        self.state = {
            'current_state': self.STATE_TOP2_IA,
            'last_matchday': None,
            'last_result': None,
            'consecutive_zero_two': 0,
            'total_switches': 0,
            'history': [],
            'top2_ia_zero_two_count': 0,
            'alternative_zero_two_count': 0,
        }
        self._save_state()
        logger.info("Top2Rotation: Système réinitialisé")

    def force_state(self, state: str, reason: str = ""):
        """Forcer un état spécifique."""
        if state in [self.STATE_TOP2_IA, self.STATE_ALTERNATIVE]:
            old_state = self.state['current_state']
            self.state['current_state'] = state
            self._save_state()
            logger.info(f"Top2Rotation: État forcé {old_state} → {state} ({reason})")

    def check_and_update_from_db(self, db: Session, season_id: int = None) -> Dict:
        """
        Vérifier automatiquement les résultats Top2 depuis la base de données
        et mettre à jour l'état de rotation si nécessaire.

        Cette méthode vérifie directement les résultats des matchs terminés,
        en prenant les 2 dernières Top2Selections par journée.

        Args:
            db: Session base de données
            season_id: ID de la saison (optionnel, utilise la saison active si non spécifié)

        Returns:
            Dict avec le résultat de la vérification
        """
        from app.models.top2_selection import Top2Selection
        from app.models.match import Match
        from datetime import datetime
        from sqlalchemy import desc

        # Obtenir la saison active si non spécifiée
        if season_id is None:
            from app.models.season import Season
            active_season = db.query(Season).filter(Season.is_active == True).first()
            if active_season:
                season_id = active_season.id
            else:
                logger.warning("Top2Rotation: Aucune saison active trouvée")
                return {'checked': False, 'reason': 'no_active_season'}

        # Trouver la dernière journée avec des matchs terminés pour cette saison
        last_matchday = db.query(func.max(Top2Selection.matchday)).join(Match).filter(
            Top2Selection.season_id == season_id,
            Match.is_completed == True,
            Match.result.isnot(None)
        ).scalar()

        if not last_matchday:
            logger.debug("Top2Rotation: Aucun match terminé trouvé")
            return {'checked': False, 'reason': 'no_completed_matches'}

        # Vérifier si on a déjà traité cette journée
        if self.state['last_matchday'] == last_matchday:
            logger.debug(f"Top2Rotation: Journée {last_matchday} déjà traitée")
            return {'checked': False, 'reason': 'already_processed', 'matchday': last_matchday}

        # Récupérer les 2 dernières Top2Selections pour cette journée
        # Prendre les sélections avec selection_rank 1 et 2 (les vrais Top 2)
        # et les plus récentes par created_at
        from sqlalchemy import desc, or_

        # Sous-requête pour obtenir les IDs des 2 dernières sélections par rank
        subq = db.query(
            Top2Selection.selection_rank,
            func.max(Top2Selection.created_at).label('max_created')
        ).join(Match).filter(
            Top2Selection.season_id == season_id,
            Top2Selection.matchday == last_matchday,
            Top2Selection.selection_rank.in_([1, 2]),
            Match.is_completed == True,
            Match.result.isnot(None)
        ).group_by(Top2Selection.selection_rank).subquery()

        # Récupérer les sélections correspondantes
        latest_selections = db.query(Top2Selection).join(
            Match, Match.id == Top2Selection.match_id
        ).join(
            subq,
            and_(
                Top2Selection.selection_rank == subq.c.selection_rank,
                Top2Selection.created_at == subq.c.max_created
            )
        ).filter(
            Top2Selection.matchday == last_matchday,
            Top2Selection.selection_rank.in_([1, 2])
        ).all()

        if len(latest_selections) < 2:
            logger.debug(f"Top2Rotation: Pas assez de sélections pour J{last_matchday}")
            return {'checked': False, 'reason': 'insufficient_selections', 'matchday': last_matchday}

        # Calculer le résultat
        correct = 0
        total = 2

        for sel in latest_selections:
            m = sel.match
            is_correct = sel.outcome == m.result

            # Mettre à jour la sélection si pas encore settled
            if sel.is_correct is None:
                sel.is_correct = is_correct
                sel.settled_at = datetime.utcnow()
                if is_correct:
                    if sel.outcome == 'V':
                        sel.profit_loss = int(round((m.odd_home - 1) * 1000)) if m.odd_home else 0
                    elif sel.outcome == 'N':
                        sel.profit_loss = int(round((m.odd_draw - 1) * 1000)) if m.odd_draw else 0
                    else:
                        sel.profit_loss = int(round((m.odd_away - 1) * 1000)) if m.odd_away else 0
                else:
                    sel.profit_loss = -1000

            if is_correct:
                correct += 1

        db.commit()

        # Déterminer la source basée sur l'attribut is_alternative de la première sélection
        # (les 2 sélections d'une même journée ont le même état)
        is_alt = any(s.is_alternative for s in latest_selections if s.is_alternative is not None)
        state_used = self.STATE_ALTERNATIVE if is_alt else self.STATE_TOP2_IA

        logger.info(f"Top2Rotation: Vérification auto J{last_matchday} = {correct}/{total} (source: {state_used})")

        # Enregistrer le résultat et potentiellement basculer
        return self.record_result(last_matchday, correct, total, state_used)


# Instance globale
_rotation_instance = None

def get_top2_rotation() -> Top2RotationSystem:
    """Obtenir l'instance globale du système de rotation."""
    global _rotation_instance
    if _rotation_instance is None:
        _rotation_instance = Top2RotationSystem()
    return _rotation_instance
