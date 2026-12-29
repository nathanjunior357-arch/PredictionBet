"""Sequence Pattern Analysis using Markov Chains and HMM."""
import numpy as np
from typing import Dict, List
from loguru import logger
from sqlalchemy.orm import Session

from app.models import Match, Team

# GLOBAL CACHE to survive across different instances and threads
_GLOBAL_LINE_SEQUENCES = None
_GLOBAL_TEAM_SEQUENCES = None

class SequencePatternAnalyzer:
    """
    Analyzes result sequences using Markov chains.
    """

    def __init__(self, sequence_length: int = 3):
        self.sequence_length = sequence_length
        self.transition_matrices: Dict[str, np.ndarray] = {}
        self.team_sequences: Dict[int, List[str]] = {}
        self.line_sequences: Dict[int, List[str]] = {}

        # States: V (home win), N (draw), D (away win) - from team perspective
        self.states = ['V', 'N', 'D']
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}

        # Initialize from global cache if available
        global _GLOBAL_LINE_SEQUENCES, _GLOBAL_TEAM_SEQUENCES
        if _GLOBAL_LINE_SEQUENCES is not None:
            self.line_sequences = _GLOBAL_LINE_SEQUENCES
        if _GLOBAL_TEAM_SEQUENCES is not None:
            self.team_sequences = _GLOBAL_TEAM_SEQUENCES

    def load_team_sequences(self, db: Session, force: bool = False):
        """Load all team result sequences from database."""
        global _GLOBAL_TEAM_SEQUENCES
        if not force and _GLOBAL_TEAM_SEQUENCES is not None:
            self.team_sequences = _GLOBAL_TEAM_SEQUENCES
            return

        logger.info("⚡ Loading team sequences from DB (this may take a few seconds)...")
        teams = db.query(Team).all()
        for team in teams:
            home_matches = db.query(Match).filter(Match.home_team_id == team.id, Match.is_completed == True).all()
            away_matches = db.query(Match).filter(Match.away_team_id == team.id, Match.is_completed == True).all()

            all_matches = list(home_matches) + list(away_matches)
            all_matches.sort(key=lambda m: m.matchday)

            sequence = []
            for match in all_matches:
                if match.home_team_id == team.id:
                    if match.result: sequence.append(match.result)
                else:
                    if match.result:
                        inverted = {'V': 'D', 'N': 'N', 'D': 'V'}
                        sequence.append(inverted.get(match.result, 'N'))
            self.team_sequences[team.id] = sequence

        _GLOBAL_TEAM_SEQUENCES = self.team_sequences
        logger.info(f"✅ Loaded sequences for {len(self.team_sequences)} teams")

    def get_sequence_probability(self, team_id: int, context: str) -> Dict[str, float]:
        """Get probability distribution for next result given context."""
        if team_id not in self.team_sequences:
            return {'V': 0.33, 'N': 0.33, 'D': 0.33}

        sequence = self.team_sequences[team_id]
        matches = []
        for i in range(len(sequence) - len(context)):
            if sequence[i:i+len(context)] == context:
                if i + len(context) < len(sequence):
                    matches.append(sequence[i + len(context)])

        if not matches:
            return {'V': 0.33, 'N': 0.33, 'D': 0.33}

        counts = {'V': 0, 'N': 0, 'D': 0}
        for m in matches:
            counts[m] = counts.get(m, 0) + 1

        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()}

    def load_line_sequences(self, db: Session, force: bool = False):
        """Load result sequences for each line position from database."""
        global _GLOBAL_LINE_SEQUENCES
        if not force and _GLOBAL_LINE_SEQUENCES is not None:
            self.line_sequences = _GLOBAL_LINE_SEQUENCES
            return

        logger.info("⚡ Loading line sequences from DB (this may take a few seconds)...")
        self.line_sequences = {}
        matches = db.query(Match).filter(Match.is_completed == True).order_by(Match.matchday).all()
        for match in matches:
            line_pos = match.line_position or 1
            if line_pos not in self.line_sequences:
                self.line_sequences[line_pos] = []
            if match.result:
                self.line_sequences[line_pos].append(match.result)

        _GLOBAL_LINE_SEQUENCES = self.line_sequences
        logger.info(f"✅ Loaded sequences for {len(self.line_sequences)} line positions")

    def get_line_sequence_probability(self, line_position: int, context: str) -> Dict[str, float]:
        """Get probability distribution for next result for a line position."""
        if line_position not in self.line_sequences:
            return {'V': 0.33, 'N': 0.33, 'D': 0.33}

        sequence = self.line_sequences[line_position]
        if len(sequence) < len(context) + 1:
            return {'V': 0.33, 'N': 0.33, 'D': 0.33}

        matches = []
        context_list = list(context)
        for i in range(len(sequence) - len(context)):
            if sequence[i:i+len(context)] == context_list:
                if i + len(context) < len(sequence):
                    matches.append(sequence[i + len(context)])

        if not matches:
            return {'V': 0.33, 'N': 0.33, 'D': 0.33}

        counts = {'V': 0, 'N': 0, 'D': 0}
        for m in matches:
            counts[m] = counts.get(m, 0) + 1

        total = sum(counts.values())
        return {k: v / total for k, v in counts.items()}

    def get_line_form_analysis(self, line_position: int) -> Dict:
        """Analyze recent form for a line position."""
        if line_position not in self.line_sequences:
            return {'sequence': '', 'recent_form': '', 'stats': {}}

        sequence = self.line_sequences[line_position]
        recent = sequence[-10:] if len(sequence) >= 10 else sequence

        return {
            'sequence': ''.join(sequence),
            'recent_form': ''.join(recent[-5:]),
            'total_matches': len(sequence),
            'stats': {
                'V_rate': sequence.count('V') / len(sequence) if sequence else 0,
                'N_rate': sequence.count('N') / len(sequence) if sequence else 0,
                'D_rate': sequence.count('D') / len(sequence) if sequence else 0,
            }
        }
