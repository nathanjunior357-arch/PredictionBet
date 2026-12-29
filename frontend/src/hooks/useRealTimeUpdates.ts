import { useEffect } from 'react';
import socketService from '../services/socket';

export function useRealTimeUpdates(callbacks: Record<string, (data?: any) => void>) {
  useEffect(() => {
    socketService.connect();

    const unsubs = Object.entries(callbacks).map(([event, callback]) => {
      return socketService.subscribe(event, callback);
    });

    return () => {
      unsubs.forEach(unsub => unsub());
    };
  }, []); // Only connect once on mount
}

/**
 * Hook to force refresh when ANY real-time event occurs
 * Useful for simple "reload everything" behavior
 */
export function useRefreshOnUpdate(refreshCallback: () => void) {
  useEffect(() => {
    socketService.connect();
    
    // Listen to major data change events
    const unsubMatch = socketService.subscribe('match_completed', refreshCallback);
    const unsubUpcoming = socketService.subscribe('upcoming_matches_updated', refreshCallback);
    const unsubPrediction = socketService.subscribe('prediction_generated', refreshCallback);
    const unsubSeason = socketService.subscribe('season_created', (data: any) => {
      // If season created with reset_all flag, do a complete refresh
      if (data?.reset_all) {
        // Force complete page reload to reset all state
        window.location.reload();
      } else {
        refreshCallback();
      }
    });
    const unsubSelection = socketService.subscribe('dynamic_selection', refreshCallback);
    
    const unsubBackground = socketService.subscribe('background_processing_done', () => {
      refreshCallback();
    });
    
    return () => {
      unsubMatch();
      unsubUpcoming();
      unsubPrediction();
      unsubSeason();
      unsubSelection();
      unsubBackground();
    };
  }, [refreshCallback]);
}

/**
 * Hook specifically for season reset
 */
export function useSeasonReset(resetCallback: () => void) {
  useEffect(() => {
    socketService.connect();
    
    const unsubSeason = socketService.subscribe('season_created', (data: any) => {
      if (data?.reset_all) {
        resetCallback();
      }
    });
    
    const unsubReset = socketService.subscribe('reset_all_data', () => {
      resetCallback();
    });
    
    return () => {
      unsubSeason();
      unsubReset();
    };
  }, [resetCallback]);
}
