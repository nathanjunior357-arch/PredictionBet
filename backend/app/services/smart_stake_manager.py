"""
SmartStakeManager — Système de gestion intelligente des mises.
Ajuste le stake et la confiance basés sur des patterns statistiques identifiés.
"""
from loguru import logger
from typing import Dict

class SmartStakeManager:
    """
    Gère les multiplicateurs de mise et les ajustements de confiance.
    Analyse les risques spécifiques (ex: favoris à domicile avec cote élevée).
    """

    def __init__(self):
        logger.info("SmartStakeManager initialized")

    def calculate_stake_multiplier(
        self,
        predicted: str,
        confidence: float,
        odd_home: float,
        odd_draw: float,
        odd_away: float,
        prob_v: float,
        prob_n: float,
        prob_d: float,
        home_team: str = ""
    ) -> Dict:
        """
        Calcule un multiplicateur de mise basé sur le profil de risque du match.
        """
        multiplier = 1.0
        reason = "Profil de risque standard"
        risk_level = "LOW"
        should_bet = True

        # ── RÈGLE 1: Le piège du favori à domicile (Cote > 2.50) ──────────
        # Historiquement, les victoires 'V' avec cote > 2.50 ont une précision faible (~26%)
        if predicted == 'V' and odd_home > 2.50:
            multiplier = 0.2
            reason = "V avec cote > 2.50 (Risque de surprise élevé)"
            risk_level = "VERY_HIGH"
            should_bet = False

        # ── RÈGLE 2: Le favori "Safe" (Cote < 1.50) ──────────────────────
        # Précision historique élevée (~74%) si la confiance est au rendez-vous
        elif predicted == 'V' and odd_home < 1.50 and confidence >= 0.50:
            multiplier = 1.25
            reason = "Favori solide (< 1.50) + Confiance élevée (Boost)"
            risk_level = "LOW"

        # ── RÈGLE 3: Alerte Nul (Conférence basse + Cotes serrées) ────────
        elif predicted == 'N' and abs(odd_home - odd_away) < 0.5:
            if confidence > 0.40:
                multiplier = 1.1
                reason = "Match nul probable (Cotes serrées + Confiance)"
                risk_level = "MEDIUM"
            else:
                multiplier = 0.7
                reason = "Nul incertain (Confiance faible)"
                risk_level = "MEDIUM"

        # ── RÈGLE 4: Sécurité Confiance ────────────────────────────────
        if confidence < 0.40:
            multiplier = min(multiplier, 0.5)
            reason = f"Confiance trop faible ({confidence:.2f})"
            should_bet = False
            risk_level = "HIGH"

        return {
            'multiplier': multiplier,
            'reason': reason,
            'risk_level': risk_level,
            'should_bet': should_bet
        }

    def adjust_confidence(
        self,
        confidence: float,
        predicted: str,
        odd_home: float,
        odd_draw: float,
        odd_away: float
    ) -> float:
        """
        Ajuste mathématiquement la confiance selon la difficulté du pari.
        """
        adjusted = confidence

        # Les nuls sont intrinsèquement plus difficiles à prédire
        if predicted == 'N':
            adjusted *= 0.9

        # Les grosses cotes nécessitent une confiance "réelle" plus élevée
        odds = odd_home if predicted == 'V' else odd_draw if predicted == 'N' else odd_away
        if odds > 3.5:
            adjusted *= 0.85

        return float(max(0.1, min(0.99, adjusted)))
