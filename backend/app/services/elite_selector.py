# Elite selector: DISABLED
# This file is kept for compatibility but all logic is disabled.
# Original implementation moved to elite_selector.py.bak

def get_elite_selector():
    """Return a no-op elite selector to avoid import errors."""
    class NoOpElite:
        def __init__(self):
            self.config = {}
            self.state = {'predictions_used': 0, 'candidates_rejected': 0, 'elite_predictions': []}
        def ensure_season(self, season_id): pass
        def get_slots_remaining(self): return 0
        def evaluate_matchday(self, *args, **kwargs): return []
        def get_status(self): return {
            'max_predictions': 0,
            'predictions_used': 0,
            'slots_remaining': 0,
            'elite_predictions': [],
            'candidates_rejected': 0,
            'correct_count': 0,
            'verified_count': 0,
            'accuracy': None,
            'total_profit': 0,
        }
        def reset_for_season(self, season_id): pass
    return NoOpElite()
