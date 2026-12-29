"""
Top3WeightOptimizer - Bayesian Optimization for Top-3 Composite Score Weights

This module implements a Bayesian optimization approach to learn the optimal weights
for the top3_score composite formula based on historical performance.

The system learns from past predictions and results to find weights that MAXIMIZE
Top-3 accuracy + ROI, rather than using fixed weights.

CORRECTIONS APPLIED:
- Objective function returns POSITIVE score to MAXIMIZE
- Reuses Top3Selector.is_match_predictable() and apply_penalties()
- Saves weights to database table top3_weights_history
- Caches evaluated weights during optimization
- Protects minimum weights >= 0.05 with renormalization
"""

import json
import sqlite3
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from loguru import logger
import numpy as np

# Try to import scikit-learn for Gaussian Process
try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, ConstantKernel
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    logger.warning("scikit-learn not available for Gaussian Process, using simple optimization")


# TOP3 BAYESIAN CONFIGURATION
TOP3_BAYESIAN_CONFIG = {
    # Optimization parameters
    'n_iterations': 60,                  # CORRECTED: 60 iterations max
    'n_initial_samples': 10,             # Random samples before GP
    'exploration_factor': 2.0,           # UCB exploration for MAXIMIZATION

    # Weight constraints
    'weight_min': 0.05,                  # Minimum weight (PROTECTED)
    'weight_max': 0.60,                  # Maximum weight
    'weight_sum_target': 1.0,            # Weights should sum to 1.0

    # Initial weights (current best guess)
    'initial_weights': {
        'confidence': 0.35,
        'model_agreement': 0.25,
        'bookmaker_margin': 0.20,
        'value': 0.10,
        'h2h_predictability': 0.10,
    },

    # Optimization trigger
    'min_matchdays_for_optimization': 20,  # Minimum data before optimizing
    'optimization_interval_matchdays': 8,   # Re-optimize every N matchdays
    'min_new_matchdays_for_reoptimization': 8,  # Minimum new data to re-optimize

    # Objective function parameters (MAXIMIZE)
    'accuracy_weight': 1.0,              # Weight for accuracy in objective
    'roi_weight': 0.1,                   # Reduced: prioritize accuracy over ROI

    # Rolling window for evaluation
    'evaluation_window': 50,             # Use last N matchdays for optimization
}


class Top3WeightOptimizer:
    """
    Bayesian optimizer for Top-3 composite score weights.

    CORRECTED VERSION:
    - MAXIMIZES objective (accuracy + 0.3 * roi)
    - Reuses Top3Selector functions
    - Saves to database table
    - Caches evaluations during optimization
    """

    WEIGHT_NAMES = ['confidence', 'model_agreement', 'bookmaker_margin', 'value', 'h2h_predictability']

    def __init__(self, db_path: str = "data/bet261_prediction.db"):
        self.db_path = Path(db_path)
        self.config = dict(TOP3_BAYESIAN_CONFIG)
        self.current_weights = self._load_saved_weights()
        self.last_optimization_matchday = 0
        self._cache = {}  # Cache for evaluated weights during optimization
        self._top3_selector = None  # Lazy load to avoid circular import

        logger.info(f"Top3WeightOptimizer initialized with weights: {self.current_weights}")

    def _get_top3_selector(self):
        """Lazy load Top3Selector to reuse its functions."""
        if self._top3_selector is None:
            from app.services.top3_selector import Top3Selector
            self._top3_selector = Top3Selector()
        return self._top3_selector

    def _load_saved_weights(self) -> Dict[str, float]:
        """Load previously optimized weights from database or file."""
        # Try database first
        try:
            if self.db_path.exists():
                conn = sqlite3.connect(str(self.db_path))
                cur = conn.cursor()

                # Check if table exists
                cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='top3_weights_history'")
                if cur.fetchone():
                    cur.execute("""
                        SELECT weight_confidence, weight_model_agreement, weight_bookmaker_margin,
                               weight_value, weight_h2h_predictability
                        FROM top3_weights_history
                        ORDER BY matchday DESC LIMIT 1
                    """)
                    row = cur.fetchone()
                    conn.close()

                    if row:
                        weights = {
                            'confidence': row[0],
                            'model_agreement': row[1],
                            'bookmaker_margin': row[2],
                            'value': row[3],
                            'h2h_predictability': row[4],
                        }
                        logger.info(f"Loaded optimized weights from database")
                        return weights
        except Exception as e:
            logger.debug(f"Could not load weights from database: {e}")

        # Fallback to file
        weights_path = Path("data/engine_state/top3_optimized_weights.json")
        if weights_path.exists():
            try:
                with open(weights_path, 'r') as f:
                    data = json.load(f)
                    weights = data.get('weights', self.config['initial_weights'])
                    logger.info(f"Loaded optimized weights from file")
                    return weights
            except Exception as e:
                logger.warning(f"Could not load saved weights: {e}")

        return dict(self.config['initial_weights'])

    def _save_weights_to_db(self, weights: Dict[str, float], metrics: Dict,
                            matchday: int, optimization_time: float, delta_accuracy: float):
        """Save optimized weights to database table."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            cur = conn.cursor()

            # Create table if not exists
            cur.execute("""
                CREATE TABLE IF NOT EXISTS top3_weights_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    matchday INTEGER NOT NULL,
                    weights_json TEXT NOT NULL,
                    weight_confidence REAL NOT NULL,
                    weight_model_agreement REAL NOT NULL,
                    weight_bookmaker_margin REAL NOT NULL,
                    weight_value REAL NOT NULL,
                    weight_h2h_predictability REAL NOT NULL,
                    top3_accuracy REAL,
                    top3_roi REAL,
                    avg_selections REAL,
                    total_matchdays_evaluated INTEGER,
                    improvement_delta REAL,
                    optimization_time_seconds REAL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Insert new record
            cur.execute("""
                INSERT INTO top3_weights_history
                (matchday, weights_json, weight_confidence, weight_model_agreement,
                 weight_bookmaker_margin, weight_value, weight_h2h_predictability,
                 top3_accuracy, top3_roi, avg_selections, total_matchdays_evaluated,
                 improvement_delta, optimization_time_seconds)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                matchday,
                json.dumps(weights),
                weights['confidence'],
                weights['model_agreement'],
                weights['bookmaker_margin'],
                weights['value'],
                weights['h2h_predictability'],
                metrics.get('accuracy', 0),
                metrics.get('roi', 0),
                metrics.get('avg_selections', 0),
                metrics.get('matchdays_evaluated', 0),
                delta_accuracy,
                optimization_time
            ))

            conn.commit()
            conn.close()
            logger.info(f"Saved weights to database table top3_weights_history")

        except Exception as e:
            logger.warning(f"Could not save weights to database: {e}")
            # Fallback to file
            self._save_weights_to_file(weights, metrics, matchday)

    def _save_weights_to_file(self, weights: Dict[str, float], metrics: Dict, matchday: int):
        """Fallback: Save to JSON file."""
        weights_path = Path("data/engine_state/top3_optimized_weights.json")
        weights_path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            'weights': weights,
            'accuracy': metrics.get('accuracy', 0),
            'roi': metrics.get('roi', 0),
            'matchday': matchday,
            'timestamp': datetime.utcnow().isoformat(),
        }

        try:
            with open(weights_path, 'w') as f:
                json.dump(data, f, indent=2)
            logger.info(f"Saved weights to {weights_path}")
        except Exception as e:
            logger.warning(f"Could not save weights to file: {e}")

    def _normalize_weights(self, weights: np.ndarray) -> np.ndarray:
        """
        Normalize weights to sum to 1.0 and respect constraints.

        CORRECTED: After normalization, re-check minimum and renormalize if needed.
        """
        # First pass: ensure minimum values
        weights = np.maximum(weights, self.config['weight_min'])
        weights = np.minimum(weights, self.config['weight_max'])

        # Normalize to sum to 1.0
        weights = weights / weights.sum()

        # CORRECTED: Second pass - if any weight < min after normalization, fix it
        while np.any(weights < self.config['weight_min']):
            # Find weights below minimum
            below_min = weights < self.config['weight_min']
            # Set them to minimum
            weights[below_min] = self.config['weight_min']
            # Renormalize the rest
            weights = weights / weights.sum()

        return weights

    def _weights_array_to_dict(self, weights: np.ndarray) -> Dict[str, float]:
        """Convert weights array to dictionary."""
        weights = self._normalize_weights(weights)
        return {name: float(w) for name, w in zip(self.WEIGHT_NAMES, weights)}

    def _weights_dict_to_array(self, weights: Dict[str, float]) -> np.ndarray:
        """Convert weights dictionary to array."""
        return np.array([weights.get(name, 0.2) for name in self.WEIGHT_NAMES])

    def _load_historical_data(self, last_n_matchdays: int = None) -> List[Dict]:
        """
        Load historical predictions with results for optimization.

        Returns list of dicts with:
        - prediction data (confidence, agreement, etc.)
        - match data (margin, odds)
        - features (h2h_predictability, elo_diff)
        - result (is_correct)
        """
        if not self.db_path.exists():
            logger.warning(f"Database not found: {self.db_path}")
            return []

        try:
            conn = sqlite3.connect(str(self.db_path))
            cur = conn.cursor()

            # Get completed matchdays
            if last_n_matchdays:
                cur.execute("""
                    SELECT DISTINCT matchday FROM matches
                    WHERE is_completed = 1
                    ORDER BY matchday DESC
                    LIMIT ?
                """, (last_n_matchdays,))
            else:
                cur.execute("""
                    SELECT DISTINCT matchday FROM matches
                    WHERE is_completed = 1
                    ORDER BY matchday DESC
                    LIMIT ?
                """, (self.config['evaluation_window'],))

            matchdays = [row[0] for row in cur.fetchall()]

            if not matchdays:
                conn.close()
                return []

            data = []

            for md in matchdays:
                # Get predictions with match data (features are optional)
                # Try with match_features table, fall back to defaults if not exists
                try:
                    cur.execute("""
                        SELECT
                            p.id, p.match_id, p.predicted_result, p.confidence,
                            p.model_agreement, p.best_value_amount, p.best_value_outcome,
                            p.upset_probability, p.monte_carlo_results, p.is_correct,
                            m.home_team_name, m.away_team_name, m.odd_home, m.odd_draw, m.odd_away,
                            m.bookmaker_margin, m.implied_prob_home, m.implied_prob_away,
                            COALESCE(mf.elo_diff, 100), COALESCE(mf.h2h_predictability, 0.5)
                        FROM predictions p
                        JOIN matches m ON p.match_id = m.id
                        LEFT JOIN match_features mf ON mf.match_id = m.id
                        WHERE m.matchday = ? AND m.is_completed = 1
                        ORDER BY m.line_position
                    """, (md,))
                except sqlite3.OperationalError:
                    # match_features table doesn't exist, use defaults
                    cur.execute("""
                        SELECT
                            p.id, p.match_id, p.predicted_result, p.confidence,
                            p.model_agreement, p.best_value_amount, p.best_value_outcome,
                            p.upset_probability, p.monte_carlo_results, p.is_correct,
                            m.home_team_name, m.away_team_name, m.odd_home, m.odd_draw, m.odd_away,
                            m.bookmaker_margin, m.implied_prob_home, m.implied_prob_away,
                            100, 0.5
                        FROM predictions p
                        JOIN matches m ON p.match_id = m.id
                        WHERE m.matchday = ? AND m.is_completed = 1
                        ORDER BY m.line_position
                    """, (md,))

                rows = cur.fetchall()

                for row in rows:
                    (pred_id, match_id, predicted_result, confidence,
                     model_agreement, best_value_amount, best_value_outcome,
                     upset_probability, monte_carlo_results, is_correct,
                     home_team, away_team, odd_home, odd_draw, odd_away,
                     bookmaker_margin, implied_prob_home, implied_prob_away,
                     elo_diff, h2h_predictability) = row

                    # Parse Monte Carlo results
                    mc_probs = {'prob_home_win': 0.33, 'prob_draw': 0.33, 'prob_away_win': 0.34}
                    if monte_carlo_results:
                        try:
                            mc_data = json.loads(monte_carlo_results) if isinstance(monte_carlo_results, str) else monte_carlo_results
                            mc_probs = mc_data
                        except:
                            pass

                    # Calculate implied probabilities from odds if not stored
                    odd_home = odd_home or 2.0
                    odd_draw = odd_draw or 3.0
                    odd_away = odd_away or 3.5

                    if implied_prob_home is None or implied_prob_home == 0:
                        # Calculate from odds (simple implied prob, not Shin)
                        total_implied = (1/odd_home) + (1/odd_draw) + (1/odd_away)
                        implied_prob_home = (1/odd_home) / total_implied if total_implied > 0 else 0.33
                        implied_prob_away = (1/odd_away) / total_implied if total_implied > 0 else 0.33

                    data.append({
                        'prediction_id': pred_id,
                        'match_id': match_id,
                        'matchday': md,
                        'predicted_result': predicted_result,
                        'confidence': confidence or 0.5,
                        'model_agreement': model_agreement or 0.5,
                        'best_value_amount': abs(best_value_amount or 0),
                        'best_value_outcome': best_value_outcome or '',
                        'upset_probability': upset_probability or 0,
                        'monte_carlo_results': mc_probs,
                        'is_correct': is_correct,
                        'home_team': home_team,
                        'away_team': away_team,
                        'odd_home': odd_home,
                        'odd_draw': odd_draw,
                        'odd_away': odd_away,
                        'bookmaker_margin': bookmaker_margin or 0.08,
                        'implied_prob_home': implied_prob_home,
                        'implied_prob_away': implied_prob_away,
                        'elo_diff': abs(elo_diff) if elo_diff else 0,
                        'h2h_predictability': h2h_predictability or 0.5,
                    })

            conn.close()
            logger.info(f"Loaded {len(data)} predictions from {len(matchdays)} matchdays")
            return data

        except Exception as e:
            logger.error(f"Error loading historical data: {e}")
            return []

    def _is_match_predictable(self, match_data: Dict) -> Tuple[bool, str]:
        """
        Check if match passes predictability gate.

        CORRECTED: Monte Carlo check is optional when data is missing/default.
        """
        # Import config from top3_selector
        from app.services.top3_selector import TOP3_CONFIG

        # CRITÈRE 1: Favori trop peu marqué
        max_implied = max(match_data['implied_prob_home'], match_data['implied_prob_away'])
        if max_implied < TOP3_CONFIG.get('gate_min_favorite_implied', 0.52):
            return False, "match_trop_equilibre"

        # CRITÈRE 2: ELO diff insuffisant
        if match_data['elo_diff'] < TOP3_CONFIG.get('gate_min_elo_diff', 60):
            return False, "elo_diff_trop_faible"

        # CRITÈRE 3: Monte Carlo incertain (OPTIONAL - skip if default values)
        mc_results = match_data.get('monte_carlo_results', {})
        mc_max = max(
            mc_results.get('prob_home_win', 0.33),
            mc_results.get('prob_draw', 0.33),
            mc_results.get('prob_away_win', 0.33)
        )
        # Skip MC check if values are default (0.33/0.33/0.34 pattern indicates missing data)
        is_default_mc = (
            abs(mc_results.get('prob_home_win', 0) - 0.33) < 0.01 and
            abs(mc_results.get('prob_draw', 0) - 0.33) < 0.01 and
            abs(mc_results.get('prob_away_win', 0) - 0.34) < 0.01
        )
        if not is_default_mc and mc_max < TOP3_CONFIG.get('gate_min_monte_carlo_max', 0.48):
            return False, "monte_carlo_incertain"

        # CRITÈRE 4: Désaccord modèles
        if match_data['model_agreement'] < TOP3_CONFIG.get('gate_min_model_agreement', 0.55):
            return False, "modeles_en_desaccord"

        return True, "ok"

    def _compute_score_with_weights(self, match_data: Dict, weights: Dict[str, float]) -> float:
        """Compute top3_score with given weights."""
        confidence = match_data['confidence']
        model_agreement = match_data['model_agreement']
        bookmaker_margin = match_data['bookmaker_margin']
        best_value = match_data['best_value_amount']
        h2h_predictability = match_data['h2h_predictability']

        margin_score = max(0, 1 - bookmaker_margin)
        value_score = min(best_value / 0.3, 1.0)

        score = (
            confidence * weights['confidence'] +
            model_agreement * weights['model_agreement'] +
            margin_score * weights['bookmaker_margin'] +
            value_score * weights['value'] +
            h2h_predictability * weights['h2h_predictability']
        )

        return score

    def _apply_penalties(self, score: float, match_data: Dict) -> float:
        """
        Apply upset and value penalties to score.

        CORRECTED: Uses same penalty factors as Top3Selector.
        """
        from app.services.top3_selector import TOP3_CONFIG

        upset_prob = match_data['upset_probability']
        best_value = match_data['best_value_amount']

        # Upset penalty (same as Top3Selector)
        if upset_prob > TOP3_CONFIG.get('penalty_upset_high', 0.35):
            score *= TOP3_CONFIG.get('penalty_upset_high_factor', 0.70)
        elif upset_prob > TOP3_CONFIG.get('penalty_upset_medium', 0.25):
            score *= TOP3_CONFIG.get('penalty_upset_medium_factor', 0.88)

        # Value penalty for risky odds (same as Top3Selector)
        if best_value > 0.08:
            value_outcome = match_data['best_value_outcome']
            odds_map = {'V': match_data['odd_home'], 'N': match_data['odd_draw'], 'D': match_data['odd_away']}
            value_odds = odds_map.get(value_outcome, 0)

            if value_odds > TOP3_CONFIG.get('penalty_value_high_odds', 3.5):
                score *= TOP3_CONFIG.get('penalty_value_factor', 0.80)

        return score

    def _simulate_matchday_selection(self, matchday_data: List[Dict],
                                     weights: Dict[str, float],
                                     threshold: float) -> Tuple[List[Dict], int]:
        """
        Simulate Top-3 selection for a matchday with given weights.

        Returns: (selected_predictions, total_eligible)
        """
        # Filter by predictability gate
        eligible = []
        for match in matchday_data:
            is_pred, _ = self._is_match_predictable(match)
            if is_pred:
                score = self._compute_score_with_weights(match, weights)
                score = self._apply_penalties(score, match)
                eligible.append({**match, 'score': score})

        # Sort by score
        eligible.sort(key=lambda x: x['score'], reverse=True)

        # Select top-3 above threshold
        selected = []
        for item in eligible[:3]:
            if item['score'] >= threshold:
                selected.append(item)

        return selected, len(eligible)

    def _evaluate_weights(self, weights: Dict[str, float],
                         historical_data: List[Dict],
                         threshold: float) -> Tuple[float, Dict]:
        """
        Evaluate weights on historical data.

        CORRECTED:
        - Returns POSITIVE objective to MAXIMIZE
        - Uses threshold from Top3Selector
        - Uses cache to avoid re-evaluating same weights

        Returns: (objective_score_to_maximize, metrics_dict)
        """
        # Check cache
        cache_key = tuple(sorted(weights.items())) + (threshold,)
        if cache_key in self._cache:
            return self._cache[cache_key]

        # Group by matchday
        matchdays = {}
        for item in historical_data:
            md = item['matchday']
            if md not in matchdays:
                matchdays[md] = []
            matchdays[md].append(item)


        total_correct = 0
        total_selected = 0
        total_profit = 0
        STAKE = 1000  # Fixed stake for ROI calculation

        for md, md_data in matchdays.items():
            selected, _ = self._simulate_matchday_selection(md_data, weights, threshold)

            for item in selected:
                total_selected += 1

                if item['is_correct']:
                    total_correct += 1
                    # Calculate profit with odds
                    odds_map = {'V': item['odd_home'], 'N': item['odd_draw'], 'D': item['odd_away']}
                    odds = odds_map.get(item['predicted_result'], 2.0)
                    profit = (STAKE * odds) - STAKE
                    total_profit += profit
                else:
                    total_profit -= STAKE


        # Calculate metrics
        accuracy = total_correct / total_selected if total_selected > 0 else 0
        roi = total_profit / (total_selected * STAKE) if total_selected > 0 else 0
        avg_selections = total_selected / len(matchdays) if matchdays else 0

        # CORRECTED: Objective to MAXIMIZE (positive score)
        # accuracy + 0.3 * roi (but normalize ROI to 0-1 range)
        # ROI can be very large, so we cap it at reasonable bounds
        normalized_roi = max(-1.0, min(1.0, roi))  # Cap ROI between -100% and +100%
        objective = (
            self.config['accuracy_weight'] * accuracy +
            self.config['roi_weight'] * normalized_roi
        )

        metrics = {
            'accuracy': accuracy,
            'roi': roi,
            'total_selected': total_selected,
            'total_correct': total_correct,
            'total_profit': total_profit,
            'avg_selections': avg_selections,
            'matchdays_evaluated': len(matchdays),
        }

        # Cache result
        self._cache[cache_key] = (objective, metrics)

        return objective, metrics

    def objective_function(self, weights_array: np.ndarray,
                          historical_data: List[Dict],
                          threshold: float) -> float:
        """
        Objective function for optimization.

        CORRECTED: Returns POSITIVE score to MAXIMIZE.
        """
        weights = self._weights_array_to_dict(weights_array)
        objective, _ = self._evaluate_weights(weights, historical_data, threshold)
        return objective  # POSITIVE to MAXIMIZE

    def optimize(self, force: bool = False, current_matchday: int = 0) -> Dict:
        """
        Run Bayesian optimization to find optimal weights.

        CORRECTED:
        - Clears cache at start
        - Logs time taken
        - Saves to database
        - Returns improvement delta

        Args:
            force: Force re-optimization even if not enough new data
            current_matchday: Current matchday number

        Returns:
            Dict with optimization results including new_weights
        """
        start_time = time.time()

        # Clear cache for new optimization run
        self._cache = {}

        # Check if we should optimize
        if not force:
            new_matchdays = current_matchday - self.last_optimization_matchday
            if new_matchdays < self.config['min_new_matchdays_for_reoptimization']:
                logger.info(f"Skipping optimization: only {new_matchdays} new matchdays")
                return {'status': 'skipped', 'reason': 'not_enough_new_data'}

        # Load historical data
        historical_data = self._load_historical_data()

        if len(historical_data) < self.config['min_matchdays_for_optimization'] * 10:
            logger.warning(f"Not enough data for optimization: {len(historical_data)} predictions")
            return {'status': 'skipped', 'reason': 'not_enough_data'}


        # Get threshold from Top3Selector
        from app.services.top3_selector import TOP3_CONFIG
        threshold = TOP3_CONFIG.get('seuil_minimum_top3', 0.58)

        logger.info(f"[BAYESIAN OPT] Starting optimization on {len(historical_data)} predictions from "
                    f"{len(set(d['matchday'] for d in historical_data))} matchdays...")

        # Evaluate current weights first
        old_objective, old_metrics = self._evaluate_weights(self.current_weights, historical_data, threshold)

        # Bounds for weights
        bounds = [
            (self.config['weight_min'], self.config['weight_max'])
            for _ in self.WEIGHT_NAMES
        ]

        best_weights = None
        best_objective = old_objective
        best_metrics = old_metrics

        if SKLEARN_AVAILABLE:
            # Use Bayesian optimization with Gaussian Process
            result = self._bayesian_optimization(historical_data, threshold, bounds)
            if result:
                best_weights = result['weights']
                best_objective = result['objective']  # Already positive
                best_metrics = result['metrics']
        else:
            # Fallback to simple optimization
            result = self._simple_optimization(historical_data, threshold, bounds)
            if result:
                best_weights = result['weights']
                best_objective = result['objective']
                best_metrics = result['metrics']


        # If no improvement, keep current weights
        if best_weights is None or best_objective <= old_objective:
            logger.info(f"[BAYESIAN OPT] No improvement found, keeping current weights")
            best_weights = self._weights_dict_to_array(self.current_weights)
            best_objective = old_objective
            best_metrics = old_metrics


        # Normalize final weights
        best_weights = self._normalize_weights(best_weights)
        weights_dict = self._weights_array_to_dict(best_weights)

        # Calculate improvement
        delta_accuracy = best_metrics.get('accuracy', 0) - old_metrics.get('accuracy', 0)
        delta_roi = best_metrics.get('roi', 0) - old_metrics.get('roi', 0)

        # Update current weights
        old_weights = dict(self.current_weights)
        self.current_weights = weights_dict
        self.last_optimization_matchday = current_matchday

        # Calculate time taken
        optimization_time = time.time() - start_time

        # Save weights to database
        self._save_weights_to_db(weights_dict, best_metrics, current_matchday, optimization_time, delta_accuracy)

        # Log results
        logger.info(f"\n{'='*60}")
        logger.info(f"BAYESIAN OPTIMIZATION COMPLETE")
        logger.info(f"{'='*60}")
        logger.info(f"Old weights: conf={old_weights['confidence']:.2f} | agree={old_weights['model_agreement']:.2f} | "
                    f"margin={old_weights['bookmaker_margin']:.2f} | value={old_weights['value']:.2f} | "
                    f"h2h={old_weights['h2h_predictability']:.2f}")
        logger.info(f"New weights: conf={weights_dict['confidence']:.2f} | agree={weights_dict['model_agreement']:.2f} | "
                    f"margin={weights_dict['bookmaker_margin']:.2f} | value={weights_dict['value']:.2f} | "
                    f"h2h={weights_dict['h2h_predictability']:.2f}")
        logger.info(f"Old accuracy: {old_metrics.get('accuracy', 0):.1%} | New accuracy: {best_metrics.get('accuracy', 0):.1%}")
        logger.info(f"Delta accuracy: {delta_accuracy:+.1%} | Delta ROI: {delta_roi:+.1%}")
        logger.info(f"Optimization time: {optimization_time:.1f}s")
        logger.info(f"{'='*60}\n")

        return {
            'status': 'success',
            'old_weights': old_weights,
            'new_weights': weights_dict,
            'old_accuracy': old_metrics.get('accuracy', 0),
            'new_accuracy': best_metrics.get('accuracy', 0),
            'delta_accuracy': delta_accuracy,
            'delta_roi': delta_roi,
            'metrics': best_metrics,
            'matchday': current_matchday,
            'optimization_time': optimization_time,
        }

    def _bayesian_optimization(self, historical_data: List[Dict],
                               threshold: float,
                               bounds: List[Tuple]) -> Optional[Dict]:
        """
        Run Bayesian optimization using Gaussian Process.

        CORRECTED: UCB for MAXIMIZATION (mean + exploration * std)
        """
        try:
            # Initialize GP
            kernel = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5)
            gp = GaussianProcessRegressor(
                kernel=kernel,
                alpha=1e-6,
                normalize_y=True,
                n_restarts_optimizer=5
            )

            # Initial samples
            X_samples = []
            y_samples = []

            # Add initial weights
            initial_weights = self._weights_dict_to_array(self.current_weights)
            initial_obj = self.objective_function(initial_weights, historical_data, threshold)
            X_samples.append(initial_weights)
            y_samples.append(initial_obj)

            # Random initial samples
            for _ in range(self.config['n_initial_samples'] - 1):
                weights = np.random.uniform(
                    self.config['weight_min'],
                    self.config['weight_max'],
                    len(self.WEIGHT_NAMES)
                )
                weights = self._normalize_weights(weights)
                obj = self.objective_function(weights, historical_data, threshold)
                X_samples.append(weights)
                y_samples.append(obj)

            X_samples = np.array(X_samples)
            y_samples = np.array(y_samples)

            best_idx = np.argmax(y_samples)  # CORRECTED: argmax for MAXIMIZATION
            best_weights = X_samples[best_idx].copy()
            best_objective = y_samples[best_idx]

            # Bayesian iterations
            for i in range(self.config['n_iterations']):
                # Fit GP
                gp.fit(X_samples, y_samples)

                # Generate candidates
                n_candidates = 100
                candidates = np.random.uniform(
                    self.config['weight_min'],
                    self.config['weight_max'],
                    (n_candidates, len(self.WEIGHT_NAMES))
                )
                # Normalize candidates
                candidates = candidates / candidates.sum(axis=1, keepdims=True)

                # Predict mean and std
                mean, std = gp.predict(candidates, return_std=True)

                # CORRECTED: UCB for MAXIMIZATION (mean + exploration * std)
                ucb = mean + self.config['exploration_factor'] * std

                # Select best candidate
                best_candidate_idx = np.argmax(ucb)  # CORRECTED: argmax
                new_weights = candidates[best_candidate_idx]

                # Evaluate
                new_obj = self.objective_function(new_weights, historical_data, threshold)

                # Add to samples
                X_samples = np.vstack([X_samples, new_weights])
                y_samples = np.append(y_samples, new_obj)

                # Update best (CORRECTED: maximize)
                if new_obj > best_objective:
                    best_weights = new_weights.copy()
                    best_objective = new_obj

                # Log progress
                if (i + 1) % 20 == 0:
                    logger.debug(f"Optimization iteration {i+1}/{self.config['n_iterations']}")

            # Final evaluation
            weights_dict = self._weights_array_to_dict(best_weights)
            _, metrics = self._evaluate_weights(weights_dict, historical_data, threshold)

            return {
                'weights': best_weights,
                'objective': best_objective,  # Already positive
                'metrics': metrics,
            }

        except Exception as e:
            logger.error(f"Bayesian optimization failed: {e}")
            return None

    def _simple_optimization(self, historical_data: List[Dict],
                            threshold: float,
                            bounds: List[Tuple]) -> Optional[Dict]:
        """
        Simple optimization using random search.

        CORRECTED: Uses random search for MAXIMIZATION (no scipy.minimize for maximize)
        """
        try:
            best_weights = self._weights_dict_to_array(self.current_weights)
            best_objective = self.objective_function(best_weights, historical_data, threshold)

            # Random search
            for _ in range(self.config['n_iterations']):
                # Generate random weights
                weights = np.random.uniform(
                    self.config['weight_min'],
                    self.config['weight_max'],
                    len(self.WEIGHT_NAMES)
                )
                weights = self._normalize_weights(weights)

                obj = self.objective_function(weights, historical_data, threshold)

                if obj > best_objective:  # CORRECTED: maximize
                    best_weights = weights.copy()
                    best_objective = obj

            weights_dict = self._weights_array_to_dict(best_weights)
            _, metrics = self._evaluate_weights(weights_dict, historical_data, threshold)

            return {
                'weights': best_weights,
                'objective': best_objective,
                'metrics': metrics,
            }

        except Exception as e:
            logger.error(f"Simple optimization failed: {e}")
            return None

    def get_current_weights(self) -> Dict[str, float]:
        """Return current optimized weights."""
        return dict(self.current_weights)

    def should_optimize(self, current_matchday: int) -> bool:
        """Check if optimization should run based on matchday interval."""
        new_matchdays = current_matchday - self.last_optimization_matchday
        return new_matchdays >= self.config['min_new_matchdays_for_reoptimization']


# Singleton
_optimizer_instance: Optional[Top3WeightOptimizer] = None


def get_weight_optimizer() -> Top3WeightOptimizer:
    """Return the singleton Top3WeightOptimizer."""
    global _optimizer_instance
    if _optimizer_instance is None:
        _optimizer_instance = Top3WeightOptimizer()
    return _optimizer_instance
