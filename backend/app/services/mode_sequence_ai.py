"""
ModeSequenceAI — IA Autonome de Sélection de Mode

RÔLE UNIQUE:
  Cette IA est la SEULE entité autorisée à changer le mode de prédiction
  (Mode 1 / Mode 2). Elle remplace tout changement manuel.

PRINCIPE:
  1. Enregistre chaque sélection de mode avec son résultat (par saison)
  2. Analyse les séquences passées pour détecter des patterns
  3. Compare les taux de succès Mode 1 vs Mode 2 selon la séquence récente
  4. Apprend des erreurs (saison passée + saison actuelle)
  5. Choisit automatiquement le mode optimal pour la prochaine journée

LOGIQUE DE DÉCISION (Markov Étendu):
  - Extrait les N dernières journées comme "contexte de séquence"
  - Cherche dans tout l'historique les fois où ce même contexte est apparu
  - Calcule le taux de succès de Mode 1 vs Mode 2 après ce contexte
  - Pénalise le mode qui a produit des erreurs récentes (0/2)
  - Recommande le mode avec le meilleur score ajusté
"""

import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from loguru import logger
from sqlalchemy.orm import Session

# CONSTANTES DE L'IA

# Profondeur de la fenêtre de séquence (nombre de journées passées à analyser)
SEQUENCE_WINDOW = 3

# Poids par saison (la saison courante pèse plus)
SEASON_WEIGHTS = {
    0: 2.0,   # Saison actuelle
    1: 1.5,   # N-1
    2: 1.2,   # N-2
    3: 1.0,   # N-3 et plus anciens
}

# Pénalité pour 0/2 récents (les 3 dernières journées)
RECENT_ERROR_PENALTY = 0.30

# Bonus pour 2/2 récents (les 3 dernières journées)
RECENT_SUCCESS_BONUS = 0.20

# Minimum d'occurrences pour faire confiance à un pattern
MIN_PATTERN_OCCURRENCES = 2

# Chemin de sauvegarde JSON (backup en cas de problème DB)
STATE_PATH = Path("data/engine_state/mode_sequence_ai.json")


class ModeSequenceAI:
    """
    IA Autonome de Sélection de Mode.

    Elle apprend des séquences historiques pour prédire le meilleur mode
    (1 ou 2) à utiliser pour la prochaine journée.
    """

    def __init__(self):
        self._state = self._load_state()
        logger.info(
            f"🤖 ModeSequenceAI initialisée | "
            f"Historique: {len(self._state.get('history', []))} entrées | "
            f"Mode actuel: {self._state.get('current_mode_type', 1)}"
        )

    # PERSISTANCE

    def _load_state(self) -> Dict:
        """Charger l'état de l'IA depuis le fichier JSON."""
        try:
            if STATE_PATH.exists():
                with open(STATE_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception as e:
            logger.warning(f"ModeSequenceAI: Impossible de charger l'état: {e}")

        return {
            "current_mode_type": 1,
            "current_target": "V",
            "history": [],            # [{season_id, matchday, mode_type, target, hits, total, timestamp}]
            "error_counts": {},       # {mode_type: count_recent_errors}
            "last_decision": None,    # Dernière décision IA
            "total_decisions": 0,
        }

    def _save_state(self):
        """Sauvegarder l'état de l'IA en JSON."""
        try:
            STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(STATE_PATH, "w", encoding="utf-8") as f:
                json.dump(self._state, f, indent=2, ensure_ascii=False, default=str)
        except Exception as e:
            logger.warning(f"ModeSequenceAI: Impossible de sauvegarder l'état: {e}")

    # ENREGISTREMENT DES RÉSULTATS

    def record_mode_selection(
        self,
        season_id: int,
        matchday: int,
        mode_type: int,
        target_outcome: str,
        hits: Optional[int] = None,
        total: Optional[int] = None,
        db: Optional[Session] = None,
    ) -> Dict:
        """
        Enregistre une décision de mode dans l'historique.

        Args:
            season_id: ID de la saison
            matchday: Numéro de la journée
            mode_type: Mode utilisé (1 ou 2)
            target_outcome: Résultat ciblé ('V' ou 'N')
            hits: Prédictions correctes (None si pas encore joué)
            total: Total de prédictions (None si pas encore joué)
            db: Session DB optionnelle pour persistance en base

        Returns:
            L'entrée enregistrée
        """
        entry = {
            "season_id": season_id,
            "matchday": matchday,
            "mode_type": mode_type,
            "target": target_outcome,
            "hits": hits,
            "total": total,
            "timestamp": datetime.utcnow().isoformat(),
            "is_error": hits == 0 if hits is not None else None,
        }

        # Mettre à jour ou ajouter dans l'historique
        existing = next(
            (e for e in self._state["history"]
             if e["season_id"] == season_id and e["matchday"] == matchday),
            None
        )
        if existing:
            # Ne jamais écraser un résultat existant par None
            if hits is None and existing.get("hits") is not None:
                entry["hits"] = existing["hits"]
                entry["total"] = existing.get("total")
                entry["is_error"] = existing.get("is_error")
            existing.update(entry)
        else:
            self._state["history"].append(entry)
            self._state["history"] = self._state["history"][-500:]  # Garder 500 max

        # Mettre à jour les compteurs d'erreur
        if hits is not None:
            self._update_error_counts(mode_type, hits)

        self._save_state()

        # Persistance en base de données
        if db is not None:
            self._persist_to_db(db, entry)

        logger.info(
            f"🤖 ModeSequenceAI: Enregistré J{matchday} S{season_id} | "
            f"Mode {mode_type} ({target_outcome}) | "
            f"Résultat: {hits}/{total if total else '?'}"
        )
        return entry

    def settle_matchday_result(
        self,
        season_id: int,
        matchday: int,
        hits: int,
        total: int,
        db: Optional[Session] = None,
    ):
        """
        Met à jour le résultat d'une journée déjà enregistrée.

        Args:
            season_id: ID de la saison
            matchday: Numéro de la journée
            hits: Prédictions correctes
            total: Total de prédictions
            db: Session DB optionnelle
        """
        entry = next(
            (e for e in self._state["history"]
             if e["season_id"] == season_id and e["matchday"] == matchday),
            None
        )

        if entry:
            mode_type = entry["mode_type"]
            entry["hits"] = hits
            entry["total"] = total
            entry["is_error"] = hits == 0
            entry["settled_at"] = datetime.utcnow().isoformat()
            self._update_error_counts(mode_type, hits)
            self._save_state()

            # Persistance en base
            if db is not None:
                try:
                    from app.models.mode_sequence_history import ModeSequenceHistory
                    record = db.query(ModeSequenceHistory).filter(
                        ModeSequenceHistory.season_id == season_id,
                        ModeSequenceHistory.matchday == matchday,
                    ).first()
                    if record:
                        record.hits = hits
                        record.total = total
                        record.is_error = hits == 0
                        record.settled_at = datetime.utcnow()
                        db.commit()
                except Exception as e:
                    logger.warning(f"ModeSequenceAI: Erreur settle DB: {e}")

            logger.info(
                f"🤖 ModeSequenceAI: Résultat enregistré J{matchday} S{season_id} | "
                f"{hits}/{total} | Mode {mode_type}"
            )
        else:
            # Entrée non trouvée — créer directement
            logger.warning(
                f"ModeSequenceAI: Journée J{matchday} S{season_id} non trouvée. "
                f"Enregistrement du résultat quand même."
            )

    def _update_error_counts(self, mode_type: int, hits: int):
        """Met à jour les compteurs d'erreurs récentes par mode."""
        key = str(mode_type)
        if key not in self._state["error_counts"]:
            self._state["error_counts"][key] = {"recent_errors": 0, "recent_successes": 0}

        if hits == 0:
            self._state["error_counts"][key]["recent_errors"] = (
                self._state["error_counts"][key].get("recent_errors", 0) + 1
            )
        elif hits >= 2:
            self._state["error_counts"][key]["recent_successes"] = (
                self._state["error_counts"][key].get("recent_successes", 0) + 1
            )

    # ALGORITHME DE PRÉDICTION DU MEILLEUR MODE

    def predict_best_mode(
        self,
        db: Session,
        next_matchday: int,
        season_id: int,
        season_number: int = 1,
    ) -> Dict:
        """
        Prédit le meilleur mode (1 ou 2) pour la prochaine journée.

        Algorithme:
        1. Extraire la séquence récente (SEQUENCE_WINDOW dernières journées)
        2. Chercher dans tout l'historique les mêmes séquences
        3. Calculer le taux de succès Mode 1 vs Mode 2 après ces séquences
        4. Ajuster par les erreurs récentes
        5. Retourner le mode avec le meilleur score

        Args:
            db: Session DB
            next_matchday: Journée pour laquelle prédire
            season_id: ID de la saison active
            season_number: Numéro de la saison (pour les poids)

        Returns:
            Dict avec: recommended_mode, confidence, reasoning, scores
        """
        try:
            # 1. Charger l'historique complet depuis la DB (plus fiable que JSON)
            full_history = self._load_full_history_from_db(db)

            # 2. Extraire le contexte de la saison courante
            current_season_history = [
                e for e in full_history
                if e["season_id"] == season_id and e["matchday"] < next_matchday
            ]
            current_season_history.sort(key=lambda x: x["matchday"])

            # 3. Contexte séquentiel (N dernières journées)
            recent_context = current_season_history[-SEQUENCE_WINDOW:]

            # 4. DÉCISION UNIQUE : cible V ou N, basée uniquement sur
            #    la performance historique réelle de chaque cible.
            #    (Le mode_type 1/2 n'est plus une décision séparée :
            #     il est dérivé de la cible pour compatibilité DB.)
            target, target_reasoning = self._predict_target_outcome(
                full_history, season_id, self._state.get("current_target", "V"),
                recent_context=recent_context,
            )
            reasoning = {
                "decision": target_reasoning.get("decision", "—"),
                "target_decision": target_reasoning.get("decision", "—"),
                "target_v_score": target_reasoning.get("v_score"),
                "target_n_score": target_reasoning.get("n_score"),
                "v_samples": target_reasoning.get("v_samples"),
                "n_samples": target_reasoning.get("n_samples"),
            }

            # mode_type dérivé : 2 = cible V (inversé), 1 = cible N (normal)
            recommended = 2 if target == 'V' else 1

            # RÈGLE DE BASCULE SUR ERREUR 0/2 (demande utilisateur)
            # Après un 0/2 sur V avec au moins un résultat N ce jour-là,
            # on passe en N jusqu'à ce que :
            #   - N ait aussi un 0/2 → retour à la décision normale de l'IA
            #   - V soit historiquement fort (>36%) → retour à V
            forced_target = self._state.get("forced_target")
            current_settled = [
                e for e in full_history
                if e["season_id"] == season_id and e.get("hits") is not None
            ]
            current_settled.sort(key=lambda x: x["matchday"])
            last_settled = current_settled[-1] if current_settled else None

            v_rate_raw = target_reasoning.get("v_score") or 0.0

            if forced_target == "N":
                # Mode N collant : on reste en N sauf sortie de condition
                n_failed = (
                    last_settled is not None
                    and last_settled.get("target") == "N"
                    and (last_settled.get("hits") or 0) == 0
                )
                v_very_strong = v_rate_raw > 0.36
                if n_failed or v_very_strong:
                    reason = "N a échoué (0/2)" if n_failed else "V historiquement fort (>36%)"
                    self._state["forced_target"] = None
                    reasoning["forced_exit"] = reason
                    logger.info(f"🤖 ModeSequenceAI: Sortie mode N forcé — {reason}")
                else:
                    target = "N"
                    recommended = 1
                    reasoning["decision"] = f"Mode N forcé actif — {reasoning.get('decision', '')}"
                    reasoning["forced_active"] = True
            else:
                # Détection d'une erreur 0/2 sur V avec au moins un N ce jour-là
                if (
                    last_settled is not None
                    and last_settled.get("target") == "V"
                    and (last_settled.get("hits") or 0) == 0
                ):
                    had_n = self._matchday_had_draw(db, season_id, last_settled["matchday"])
                    if had_n:
                        self._state["forced_target"] = "N"
                        target = "N"
                        recommended = 1
                        reasoning["decision"] = (
                            f"Bascule N forcée — 0/2 sur V en J{last_settled['matchday']} "
                            f"avec au moins un N ce jour-là"
                        )
                        reasoning["forced_active"] = True
                        logger.info(
                            f"🤖 ModeSequenceAI: Bascule forcée V→N après 0/2 J{last_settled['matchday']}"
                        )

            # Confiance = écart entre les scores V et N (plafonnée)
            v_score = target_reasoning.get("v_score") or 0.5
            n_score = target_reasoning.get("n_score") or 0.5
            gap = abs(v_score - n_score)
            if gap < 0.05:
                confidence = 0.50
            else:
                confidence = min(0.95, 0.50 + gap)

            # Mode forcé (bascule N après 0/2) : la décision est une règle
            # de protection, pas un choix statistique V/N. L'écart V/N est
            # faible par nature → sans plancher, la confiance tombe à 50%
            # et le skip (<=60%) bloquerait la règle. On impose 65%.
            if reasoning.get("forced_active"):
                confidence = max(confidence, 0.65)

            mode1_score, mode2_score = (v_score, n_score) if target == 'V' else (n_score, v_score)

            # 7. Mettre à jour l'état
            self._state["current_mode_type"] = recommended
            self._state["current_target"] = target
            self._state["last_decision"] = {
                "matchday": next_matchday,
                "season_id": season_id,
                "recommended_mode": recommended,
                "target": target,
                "confidence": confidence,
                "mode1_score": mode1_score,
                "mode2_score": mode2_score,
                "reasoning": reasoning,
                "timestamp": datetime.utcnow().isoformat(),
            }
            self._state["total_decisions"] = self._state.get("total_decisions", 0) + 1
            self._save_state()

            logger.info(
                f"🤖 ModeSequenceAI: J{next_matchday} → cible {target} (mode_type={recommended}) | "
                f"Confiance: {confidence:.1%} | "
                f"Scores: V={v_score:.3f}, N={n_score:.3f}"
            )

            return {
                "recommended_mode": recommended,
                "target_outcome": target,
                "confidence": confidence,
                "mode1_score": mode1_score,
                "mode2_score": mode2_score,
                "reasoning": reasoning,
                "sequence_analyzed": [
                    {
                        "matchday": e["matchday"],
                        "mode_type": e["mode_type"],
                        "target": e["target"],
                        "hits": e.get("hits"),
                        "total": e.get("total"),
                    }
                    for e in recent_context
                ],
                "total_history_entries": len(full_history),
            }

        except Exception as e:
            logger.error(f"ModeSequenceAI: Erreur predict_best_mode: {e}")
            import traceback
            logger.error(traceback.format_exc())
            # Fallback: garder le mode actuel
            current = self._state.get("current_mode_type", 1)
            return {
                "recommended_mode": current,
                "target_outcome": self._state.get("current_target", "V"),
                "confidence": 0.50,
                "mode1_score": 0.5,
                "mode2_score": 0.5,
                "reasoning": {"error": str(e), "decision": "Fallback: mode actuel conservé"},
                "sequence_analyzed": [],
                "total_history_entries": 0,
            }

    def _calculate_mode_scores(
        self,
        full_history: List[Dict],
        recent_context: List[Dict],
        current_season_id: int,
        season_number: int,
    ) -> Tuple[float, float, Dict]:
        """
        Calcule les scores pour Mode 1 et Mode 2.

        Score = sum(succès_avec_ce_mode / occurrences × poids_saison)
        Ajusté par pénalités/bonus des erreurs récentes.

        Returns:
            (mode1_score, mode2_score, reasoning_dict)
        """
        reasoning = {
            "pattern_hits": 0,
            "mode1_base": 0.5,
            "mode2_base": 0.5,
            "mode1_adjustment": 0.0,
            "mode2_adjustment": 0.0,
            "pattern_detail": [],
        }

        # Calculer les scores de base par analyse de séquences
        mode1_base, mode2_base, pattern_detail = self._analyze_sequence_patterns(
            full_history, recent_context, current_season_id, season_number
        )

        reasoning["mode1_base"] = mode1_base
        reasoning["mode2_base"] = mode2_base
        reasoning["pattern_detail"] = pattern_detail
        reasoning["pattern_hits"] = len(pattern_detail)

        # Ajuster par erreurs récentes (3 dernières journées de la saison courante)
        recent_entries = [
            e for e in full_history
            if e["season_id"] == current_season_id
        ]
        recent_entries.sort(key=lambda x: x["matchday"])
        last_3 = [e for e in recent_entries if e.get("hits") is not None][-3:]

        mode1_adjustment = 0.0
        mode2_adjustment = 0.0

        for entry in last_3:
            m = entry["mode_type"]
            h = entry.get("hits", 0) or 0
            t = entry.get("total", 2) or 2

            if h == 0:  # 0/2 — pénalité
                if m == 1:
                    mode1_adjustment -= RECENT_ERROR_PENALTY / len(last_3)
                else:
                    mode2_adjustment -= RECENT_ERROR_PENALTY / len(last_3)
                reasoning["pattern_detail"].append(
                    f"Pénalité Mode {m}: 0/{t} en J{entry['matchday']}"
                )
            elif h >= t:  # 2/2 — bonus
                if m == 1:
                    mode1_adjustment += RECENT_SUCCESS_BONUS / len(last_3)
                else:
                    mode2_adjustment += RECENT_SUCCESS_BONUS / len(last_3)
                reasoning["pattern_detail"].append(
                    f"Bonus Mode {m}: {h}/{t} en J{entry['matchday']}"
                )

        reasoning["mode1_adjustment"] = mode1_adjustment
        reasoning["mode2_adjustment"] = mode2_adjustment

        # Scores finaux
        mode1_final = max(0.0, min(1.0, mode1_base + mode1_adjustment))
        mode2_final = max(0.0, min(1.0, mode2_base + mode2_adjustment))

        return mode1_final, mode2_final, reasoning

    def _analyze_sequence_patterns(
        self,
        full_history: List[Dict],
        recent_context: List[Dict],
        current_season_id: int,
        season_number: int,
    ) -> Tuple[float, float, List]:
        """
        Analyse les patterns de séquences dans tout l'historique.

        Pour chaque longueur de contexte (de SEQUENCE_WINDOW à 1):
        - Cherche dans l'historique les fois où ce contexte est apparu
        - Calcule le taux de succès Mode 1 vs Mode 2 après ce contexte

        Returns:
            (mode1_score, mode2_score, pattern_detail)
        """
        if not recent_context:
            return 0.5, 0.5, ["Pas de contexte disponible"]

        # Regrouper l'historique par saison pour calculer les poids
        seasons_in_history = list(set(e["season_id"] for e in full_history))
        seasons_in_history.sort(reverse=True)  # Plus récente en premier

        season_weight_map = {}
        for i, sid in enumerate(seasons_in_history):
            gap = i  # 0 = actuelle, 1 = N-1, ...
            season_weight_map[sid] = SEASON_WEIGHTS.get(gap, SEASON_WEIGHTS[3])

        # Ordonner l'historique par saison + journée
        history_by_season: Dict[int, List[Dict]] = defaultdict(list)
        for entry in full_history:
            if entry.get("hits") is not None:  # Seulement les journées avec résultats
                history_by_season[entry["season_id"]].append(entry)

        for sid in history_by_season:
            history_by_season[sid].sort(key=lambda x: x["matchday"])

        # Accumulation des scores pondérés
        mode1_weighted_sum = 0.0
        mode2_weighted_sum = 0.0
        total_weight = 0.0
        pattern_detail = []

        # Essayer différentes longueurs de contexte (du plus long au plus court)
        for window_len in range(len(recent_context), 0, -1):
            context_signature = self._make_signature(recent_context[-window_len:])

            for sid, season_history in history_by_season.items():
                weight = season_weight_map.get(sid, 1.0)

                # Chercher ce pattern dans la saison
                for i in range(len(season_history) - window_len):
                    candidate_window = season_history[i:i + window_len]
                    candidate_sig = self._make_signature(candidate_window)

                    if candidate_sig != context_signature:
                        continue

                    # On a trouvé le pattern — regarder ce qui suit
                    next_idx = i + window_len
                    if next_idx >= len(season_history):
                        continue

                    next_entry = season_history[next_idx]
                    next_mode = next_entry["mode_type"]
                    next_hits = next_entry.get("hits", 0) or 0
                    next_total = next_entry.get("total", 2) or 2

                    # Succès = au moins 1/2
                    success = 1.0 if next_hits >= 1 else 0.0

                    # Score pondéré par la fenêtre (séquence longue = plus de poids)
                    pattern_weight = weight * window_len

                    if next_mode == 1:
                        mode1_weighted_sum += success * pattern_weight
                        total_weight += pattern_weight
                    else:
                        mode2_weighted_sum += success * pattern_weight
                        total_weight += pattern_weight

                    pattern_detail.append(
                        f"J{next_entry['matchday']} S{sid}: "
                        f"Mode {next_mode} → {next_hits}/{next_total} "
                        f"[fenêtre={window_len}, poids={pattern_weight:.2f}]"
                    )

        # Scores finaux
        if total_weight > 0:
            # Normaliser
            total = mode1_weighted_sum + mode2_weighted_sum
            if total > 0:
                mode1_score = mode1_weighted_sum / total
                mode2_score = mode2_weighted_sum / total
            else:
                mode1_score = 0.5
                mode2_score = 0.5
        else:
            # Pas de pattern trouvé — scores neutres
            mode1_score = 0.5
            mode2_score = 0.5
            pattern_detail.append("Aucun pattern similaire trouvé dans l'historique")

        return mode1_score, mode2_score, pattern_detail[:20]  # Limiter le détail

    def _make_signature(self, entries: List[Dict]) -> str:
        """
        Crée une signature de séquence pour comparaison dans les chaînes de Markov.
        Format: "mode_type:target|..." (ex: "2:V|1:V|2:V")

        Permet de trouver des séquences identiques de choix de modes dans l'historique
        sans être bloqué par des statuts 'pending' vs 'partial'.
        """
        parts = []
        for e in entries:
            mode = e.get("mode_type", 1)
            target = e.get("target", "V")
            parts.append(f"{mode}:{target}")

        return "|".join(parts)

    def _predict_target_outcome(
        self,
        full_history: List[Dict],
        current_season_id: int,
        current_target: str = "V",
        recent_context: List[Dict] = None,
    ) -> Tuple[str, Dict]:
        """
        Choisit la cible (V ou N) la plus fiable pour la prochaine journée.

        Deux sources combinées :
        1. Taux de réussite global pondéré de chaque cible (saison + récence)
        2. Taux CONDITIONNÉ PAR SÉQUENCE : quand les dernières journées
           (contexte récent) se sont produites dans l'historique,
           quelle cible a réussi juste après ?

        Returns:
            (target, reasoning_dict)
        """
        reasoning = {
            "v_score": 0.5,
            "n_score": 0.5,
            "v_samples": 0,
            "n_samples": 0,
            "seq_v_score": None,
            "seq_n_score": None,
            "seq_matches": 0,
            "decision": "—",
        }

        # Historique réglé uniquement (hits connus)
        settled = [
            e for e in full_history
            if e.get("hits") is not None and e.get("target") in ("V", "N")
        ]
        if not settled:
            reasoning["decision"] = "Pas d'historique — cible V par défaut (issue la plus fréquente)"
            return "V", reasoning

        # Poids par saison (réutilise SEASON_WEIGHTS: actuelle ×2.0, N-1 ×1.5, ...)
        seasons = sorted({e["season_id"] for e in settled}, reverse=True)
        season_weight = {sid: SEASON_WEIGHTS.get(i, SEASON_WEIGHTS[3]) for i, sid in enumerate(seasons)}

        # Regrouper par saison pour pondérer la récence des journées
        by_season: Dict[int, List[Dict]] = defaultdict(list)
        for e in settled:
            by_season[e["season_id"]].append(e)
        for sid in by_season:
            by_season[sid].sort(key=lambda x: x.get("matchday", 0))

        scores = {"V": 0.0, "N": 0.0}
        weights = {"V": 0.0, "N": 0.0}
        counts = {"V": 0, "N": 0}

        for sid, entries in by_season.items():
            sw = season_weight.get(sid, 1.0)
            max_md = entries[-1].get("matchday", 0)
            for e in entries:
                target = e["target"]
                hits = e.get("hits") or 0
                total = e.get("total") or 2
                # Succès = proportion de hits (0, 0.5, 1)
                success = hits / max(total, 1)
                # Pondération: saison + récence (10 dernières journées ×1.5)
                md = e.get("matchday", 0)
                recency = 1.5 if (max_md - md) < 10 else 1.0
                w = sw * recency
                scores[target] += success * w
                weights[target] += w
                counts[target] += 1

        if weights["V"] <= 0 and weights["N"] <= 0:
            reasoning["decision"] = "Aucun poids — cible V par défaut"
            return "V", reasoning

        v_rate = scores["V"] / weights["V"] if weights["V"] > 0 else 0.0
        n_rate = scores["N"] / weights["N"] if weights["N"] > 0 else 0.0

        # Pénalité erreurs récentes par cible (3 dernières journées réglées de la saison courante)
        current_settled = sorted(
            by_season.get(current_season_id, []),
            key=lambda x: x.get("matchday", 0)
        )[-3:]
        penalty = {"V": 0.0, "N": 0.0}
        for e in current_settled:
            if (e.get("hits") or 0) == 0:
                penalty[e["target"]] += RECENT_ERROR_PENALTY / max(len(current_settled), 1)

        v_final = max(0.0, min(1.0, v_rate - penalty["V"]))
        n_final = max(0.0, min(1.0, n_rate - penalty["N"]))

        # ANALYSE CONDITIONNÉE PAR SÉQUENCE
        # "Après CETTE séquence de journées, quelle cible a marché ?"
        seq_v_sum = 0.0
        seq_n_sum = 0.0
        seq_w = 0.0
        seq_matches = 0

        if recent_context:
            # Signature du contexte récent (mode:target|...)
            ctx = recent_context[-min(len(recent_context), 3):]
            ctx_sig = self._make_signature(ctx)
            ctx_len = len(ctx)

            for sid, season_history in by_season.items():
                sw = season_weight.get(sid, 1.0)
                for i in range(len(season_history) - ctx_len):
                    window = season_history[i:i + ctx_len]
                    if self._make_signature(window) != ctx_sig:
                        continue
                    next_idx = i + ctx_len
                    if next_idx >= len(season_history):
                        continue
                    nxt = season_history[next_idx]
                    if nxt.get("hits") is None:
                        continue
                    success = (nxt.get("hits") or 0) / max(nxt.get("total") or 2, 1)
                    w = sw * ctx_len
                    if nxt["target"] == "V":
                        seq_v_sum += success * w
                    else:
                        seq_n_sum += success * w
                    seq_w += w
                    seq_matches += 1

        reasoning["seq_matches"] = seq_matches

        if seq_w > 0 and seq_matches >= 2:
            seq_v = seq_v_sum / seq_w
            seq_n = seq_n_sum / seq_w
            reasoning["seq_v_score"] = round(seq_v, 3)
            reasoning["seq_n_score"] = round(seq_n, 3)
            # Mélange : 60% séquence (conditionnel) + 40% global
            v_final = max(0.0, min(1.0, 0.6 * seq_v + 0.4 * v_final))
            n_final = max(0.0, min(1.0, 0.6 * seq_n + 0.4 * n_final))

        reasoning.update({
            "v_score": round(v_final, 3),
            "n_score": round(n_final, 3),
            "v_samples": counts["V"],
            "n_samples": counts["N"],
        })

        # Échantillon insuffisant → V par défaut (issue la plus fréquente ~45% vs ~25%)
        if counts["V"] + counts["N"] < 4:
            reasoning["decision"] = f"Échantillon faible ({counts['V'] + counts['N']}) — V par défaut"
            return "V", reasoning

        # Marge faible → conserver la cible actuelle (évite le yo-yo)
        if abs(v_final - n_final) < 0.05:
            target = current_target if current_target in ("V", "N") else "V"
            reasoning["decision"] = f"Égalité ({v_final:.3f} vs {n_final:.3f}) — conservation {target}"
            return target, reasoning

        if v_final > n_final:
            reasoning["decision"] = f"V plus fiable ({v_final:.3f} > {n_final:.3f})"
            return "V", reasoning
        else:
            reasoning["decision"] = f"N plus fiable ({n_final:.3f} > {v_final:.3f})"
            return "N", reasoning

    def _matchday_had_draw(self, db: Session, season_id: int, matchday: int) -> bool:
        """
        Vérifie si au moins un match complété de la journée
        s'est terminé par un nul (résultat 'N').
        """
        try:
            from app.models.match import Match
            count = db.query(Match).filter(
                Match.season_id == season_id,
                Match.matchday == matchday,
                Match.is_completed == True,
                Match.result == 'N',
            ).count()
            return count >= 1
        except Exception as e:
            logger.warning(f"ModeSequenceAI: Erreur _matchday_had_draw: {e}")
            return False

    # CHARGEMENT DE L'HISTORIQUE

    def _load_full_history_from_db(self, db: Session) -> List[Dict]:
        """
        Charge l'historique complet des décisions de mode depuis la DB.
        Fusionne avec l'historique JSON local pour robustesse.
        """
        db_history = []
        try:
            from app.models.mode_sequence_history import ModeSequenceHistory
            records = db.query(ModeSequenceHistory).order_by(
                ModeSequenceHistory.season_id,
                ModeSequenceHistory.matchday
            ).all()

            for r in records:
                db_history.append({
                    "season_id": r.season_id,
                    "matchday": r.matchday,
                    "mode_type": r.mode_type,
                    "target": r.target_outcome,
                    "hits": r.hits,
                    "total": r.total,
                    "is_error": r.is_error,
                    "timestamp": r.created_at.isoformat() if r.created_at else None,
                })
        except Exception as e:
            logger.warning(f"ModeSequenceAI: Impossible de charger l'historique DB: {e}")
            # Fallback sur JSON
            db_history = self._state.get("history", [])

        # Si DB vide, utiliser JSON
        if not db_history:
            db_history = self._state.get("history", [])

        # Fusionner: DB prioritaire, JSON pour les entrées manquantes
        db_keys = {(e["season_id"], e["matchday"]) for e in db_history}
        json_history = self._state.get("history", [])
        for entry in json_history:
            key = (entry.get("season_id"), entry.get("matchday"))
            if key not in db_keys and None not in key:
                db_history.append(entry)

        return db_history

    def _persist_to_db(self, db: Session, entry: Dict):
        """Persist une entrée dans la table mode_sequence_history."""
        try:
            from app.models.mode_sequence_history import ModeSequenceHistory

            # Chercher si elle existe déjà
            existing = db.query(ModeSequenceHistory).filter(
                ModeSequenceHistory.season_id == entry["season_id"],
                ModeSequenceHistory.matchday == entry["matchday"],
            ).first()

            last_decision = self._state.get("last_decision", {})

            if existing:
                existing.mode_type = entry["mode_type"]
                existing.target_outcome = entry["target"]
                # Ne mettre à jour les résultats que s'ils sont fournis (ne pas écraser par None)
                if entry.get("hits") is not None:
                    existing.hits = entry.get("hits")
                    existing.total = entry.get("total")
                    existing.is_error = entry.get("is_error")
                    existing.settled_at = datetime.utcnow()
                existing.ai_confidence = last_decision.get("confidence")
                existing.ai_recommended_mode = last_decision.get("recommended_mode")
                existing.ai_reasoning = json.dumps(last_decision.get("reasoning", {}), ensure_ascii=False)
                existing.mode1_score = last_decision.get("mode1_score")
                existing.mode2_score = last_decision.get("mode2_score")
            else:
                record = ModeSequenceHistory(
                    season_id=entry["season_id"],
                    matchday=entry["matchday"],
                    mode_type=entry["mode_type"],
                    target_outcome=entry["target"],
                    hits=entry.get("hits"),
                    total=entry.get("total"),
                    is_error=entry.get("is_error"),
                    ai_confidence=last_decision.get("confidence"),
                    ai_recommended_mode=last_decision.get("recommended_mode"),
                    ai_reasoning=json.dumps(last_decision.get("reasoning", {}), ensure_ascii=False),
                    mode1_score=last_decision.get("mode1_score"),
                    mode2_score=last_decision.get("mode2_score"),
                    sequence_matches_found=len(last_decision.get("sequence_analyzed", [])),
                )
                db.add(record)

            db.commit()
        except Exception as e:
            logger.warning(f"ModeSequenceAI: Erreur persist_to_db: {e}")
            try:
                db.rollback()
            except Exception:
                pass

    # STATUT ET INFORMATION

    def get_status(self, db: Optional[Session] = None) -> Dict:
        """Retourne l'état complet de l'IA pour affichage."""
        last = self._state.get("last_decision") or {}
        history = self._state.get("history", [])

        # Stats de performance
        settled = [e for e in history if e.get("hits") is not None]
        total = len(settled)
        correct = sum(1 for e in settled if (e.get("hits") or 0) >= 1)
        perfect = sum(1 for e in settled if (e.get("hits") or 0) >= (e.get("total") or 2))
        errors = sum(1 for e in settled if e.get("hits") == 0)

        # Performances par mode
        mode1_entries = [e for e in settled if e["mode_type"] == 1]
        mode2_entries = [e for e in settled if e["mode_type"] == 2]

        def mode_stats(entries):
            if not entries:
                return {"total": 0, "win_rate": 0, "perfect_rate": 0}
            wins = sum(1 for e in entries if (e.get("hits") or 0) >= 1)
            perfs = sum(1 for e in entries if (e.get("hits") or 0) >= (e.get("total") or 2))
            return {
                "total": len(entries),
                "win_rate": wins / len(entries),
                "perfect_rate": perfs / len(entries),
            }

        return {
            "current_mode": self._state.get("current_mode_type", 1),
            "current_target": self._state.get("current_target", "V"),
            "total_decisions": self._state.get("total_decisions", 0),
            "total_history": total,
            "performance": {
                "total": total,
                "at_least_one": correct,
                "perfect_2_2": perfect,
                "errors_0_2": errors,
                "win_rate": correct / total if total > 0 else 0,
                "error_rate": errors / total if total > 0 else 0,
            },
            "mode1_stats": mode_stats(mode1_entries),
            "mode2_stats": mode_stats(mode2_entries),
            "last_decision": {
                "matchday": last.get("matchday"),
                "recommended_mode": last.get("recommended_mode"),
                "target": last.get("target"),
                "confidence": last.get("confidence"),
                "mode1_score": last.get("mode1_score"),
                "mode2_score": last.get("mode2_score"),
                "reasoning_summary": last.get("reasoning", {}).get("decision", "—"),
                "timestamp": last.get("timestamp"),
            },
            "recent_history": [
                {
                    "matchday": e["matchday"],
                    "season_id": e["season_id"],
                    "mode_type": e["mode_type"],
                    "target": e["target"],
                    "hits": e.get("hits"),
                    "total": e.get("total"),
                    "is_error": e.get("is_error"),
                }
                for e in sorted(history, key=lambda x: x.get("matchday", 0))[-20:]
            ],
        }

    def get_current_mode(self) -> int:
        """Retourne le mode actuel (1 ou 2)."""
        return self._state.get("current_mode_type", 1)

    def get_current_target(self) -> str:
        """Retourne le résultat ciblé actuel ('V' ou 'N')."""
        return self._state.get("current_target", "V")

    def learn_from_all_history(self, db: Session, season_id: int) -> Dict:
        """
        [DÉSACTIVÉ] Ce backfill fabriquait des entrées synthétiques
        (hits/total basés sur TOUS les matchs de la journée, total≈10)
        qui polluaient l'historique d'apprentissage de l'IA.
        L'IA n'apprend désormais QUE des vrais résultats Top2 (total=2)
        enregistrés via settle_matchday_result.
        """
        logger.info("🤖 ModeSequenceAI: learn_from_all_history désactivé — historique basé uniquement sur les vrais paris Top2")
        return {"success": False, "disabled": True, "loaded": 0, "reason": "Backfill synthétique désactivé"}


# SINGLETON

_mode_ai_instance: Optional[ModeSequenceAI] = None


def get_mode_sequence_ai() -> ModeSequenceAI:
    """Retourne l'instance singleton de la ModeSequenceAI."""
    global _mode_ai_instance
    if _mode_ai_instance is None:
        _mode_ai_instance = ModeSequenceAI()
    return _mode_ai_instance
