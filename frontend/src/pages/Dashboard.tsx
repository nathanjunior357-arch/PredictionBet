import { useState, useEffect, useRef } from 'react'
import { toast } from 'sonner'
import { Target, Calendar, RefreshCw, Loader2, PlusCircle, Activity, Zap, Crosshair, ChevronLeft, ChevronRight } from 'lucide-react'
import api from '../services/api'
import socketService from '../services/socket'


export default function Dashboard() {
  const [overview, setOverview] = useState<any>(null)
  const [top2Data, setTop2Data] = useState<any>(null)
  const [loading, setLoading] = useState(true)
  const [currentMatchday, setCurrentMatchday] = useState<number | null>(null)
  const [availableMatchdays, setAvailableMatchdays] = useState<number[]>([])
  const [currentTime, setCurrentTime] = useState(new Date())
  const [matchOffset, setMatchOffset] = useState<string>('')
  const [targetTime, setTargetTime] = useState<Date | null>(null)
  const [countdown, setCountdown] = useState<number>(0)
  const [alarmTriggered, setAlarmTriggered] = useState(false)
  const [isAlarmRinging, setIsAlarmRinging] = useState(false)
  const alarmAudioRef = useRef<HTMLAudioElement | null>(null)
  const [predictionProgress, setPredictionProgress] = useState<{count: number, total: number} | null>(null)


  // Demander la permission pour les notifications au chargement
  useEffect(() => {
    if ("Notification" in window && Notification.permission === "default") {
      Notification.requestPermission();
    }
  }, [])

  const playAlarm = () => {
    setIsAlarmRinging(true)
    // Utilisation d'un son d'alarme (beep répété)
    const audio = new Audio('https://assets.mixkit.co/active_storage/sfx/2869/2869-preview.mp3')
    audio.loop = true
    alarmAudioRef.current = audio
    audio.play().catch(() => {
      // Fallback si l'audio est bloqué
      console.warn("Audio bloqué par le navigateur")
    })

    if ("Notification" in window && Notification.permission === "granted") {
      new Notification("⏰ Temps Écoulé !", {
        body: "Le compte à rebours est terminé. Vérifiez les résultats !",
        icon: "/favicon.ico"
      })
    }
  }

  const stopAlarm = () => {
    setIsAlarmRinging(false)
    if (alarmAudioRef.current) {
      alarmAudioRef.current.pause()
      alarmAudioRef.current = null
    }
  }

  useEffect(() => {
    if (targetTime && countdown === 0 && !alarmTriggered && targetTime.getTime() < Date.now() + 2000) {
      // On déclenche seulement si le targetTime est réellement atteint (marge de 2s pour éviter les faux positifs au reset)
      playAlarm()
      setAlarmTriggered(true)
    }
  }, [countdown, targetTime, alarmTriggered])

  useEffect(() => {
    const timer = setInterval(() => {
      const now = new Date()
      setCurrentTime(now)
      
      if (targetTime) {
        const diff = Math.max(0, Math.floor((targetTime.getTime() - now.getTime()) / 1000))
        setCountdown(diff)
      }
    }, 1000)
    return () => clearInterval(timer)
  }, [targetTime])

  const calculateTarget = () => {
    const val = parseInt(matchOffset)
    if (isNaN(val) || val <= 0) return
    
    const secondsToAdd = val * 116 // 1m 56s = 116s
    const newTarget = new Date(Date.now() + secondsToAdd * 1000)
    setTargetTime(newTarget)
    setAlarmTriggered(false)
    stopAlarm()
  }

  const resetTarget = () => {
    setMatchOffset('')
    setTargetTime(null)
    setCountdown(0)
    setAlarmTriggered(false)
    stopAlarm()
  }

  const formatCountdown = (totalSeconds: number) => {
    const h = Math.floor(totalSeconds / 3600)
    const m = Math.floor((totalSeconds % 3600) / 60)
    const s = totalSeconds % 60
    return `${h > 0 ? h + 'h ' : ''}${m}m ${s}s`
  }

  const [scrapingResults, setScrapingResults] = useState(false)
  const [scrapingMatches, setScrapingMatches] = useState(false)
  const [creatingSeason, setCreatingSeason] = useState(false)
  const [modeHistory, setModeHistory] = useState<any[]>([])

  const loadDashboard = async () => {
    try {
      const data = await api.getOverview().catch(() => null)

      // Get Top 2 data via direct fetch
      let top2Response = null
      try {
        const directResponse = await fetch('/api/dashboard/top2-predictions')
        top2Response = await directResponse.json()
      } catch (error) {
        // Silently handle error
      }

      // Get mode history
      try {
        const historyData = await api.getTop2ModeHistory()
        if (historyData?.matchdays) {
          setModeHistory(historyData.matchdays)
        }
      } catch (error) {
        // Silently handle error
      }

      if (data) setOverview(data)
      if (top2Response) {
        setTop2Data(top2Response)

        // Extract available matchdays from recent results
        const matchdays = [...new Set(top2Response.recent_results?.map((r: any) => r.matchday) || [])]
          .filter((matchday: any) => typeof matchday === 'number')
          .sort((a: number, b: number) => b - a) as number[]
        setAvailableMatchdays(matchdays)

        // Force update to the latest matchday if a new one arrives
        if (matchdays.length > 0) {
          if (!currentMatchday || matchdays[0] > currentMatchday) {
            setCurrentMatchday(matchdays[0])
          }
        }
      }

    } catch (error) {
      // Silently handle error
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadDashboard()
  }, [])

  // Socket subscriptions for real-time updates
  useEffect(() => {
    const unsubProgress = socketService.subscribe('prediction_progress', (data: any) => {
      setPredictionProgress({count: data.count, total: data.total})
    })
    const unsubDone = socketService.subscribe('background_processing_done', () => {
      setPredictionProgress(null)
      loadDashboard()
    })
    return () => {
      unsubProgress()
      unsubDone()
    }
  }, [])

  const handleScrapeResults = async () => {
    setScrapingResults(true)
    try {
      const result = await api.scrapeResults()
      toast.success(result.message || `Capturé ${result.results_count} résultats`)
      loadDashboard()
    } catch (error: any) {
      toast.error(error.response?.data?.detail || error.message)
    } finally { setScrapingResults(false) }
  }

  const handleScrapeMatches = async () => {
    setScrapingMatches(true)
    try {
      const result = await api.scrapeMatches()
      toast.success(result.message || `Capturé ${result.matches_count} matchs`)
      loadDashboard()
    } catch (error: any) {
      toast.error(error.response?.data?.detail || error.message)
    } finally { setScrapingMatches(false) }
  }


  const handleNewSeason = async () => {
    if (!window.confirm('Créer une nouvelle saison ?')) return
    setCreatingSeason(true)
    try {
      const result = await api.createNewSeason()
      toast.success(result.message || `Saison ${result.season_number} créée`)
      
      // RESET COMPLET de l'état local AVANT de recharger
      setModeHistory([])
      setTop2Data(null)
      setOverview(null)
      setCurrentMatchday(null)
      setAvailableMatchdays([])
      
      // Recharger avec données fraîches de la nouvelle saison
      await loadDashboard()
    } catch (error: any) {
      toast.error(error.response?.data?.detail || error.message)
    } finally { setCreatingSeason(false) }
  }

  const handlePrevMatchday = () => {
    if (currentMatchday && availableMatchdays.length > 0) {
      const currentIndex = availableMatchdays.indexOf(currentMatchday)
      if (currentIndex < availableMatchdays.length - 1) {
        setCurrentMatchday(availableMatchdays[currentIndex + 1])
      }
    }
  }

  const handleNextMatchday = () => {
    if (currentMatchday && availableMatchdays.length > 0) {
      const currentIndex = availableMatchdays.indexOf(currentMatchday)
      if (currentIndex > 0) {
        setCurrentMatchday(availableMatchdays[currentIndex - 1])
      }
    }
  }

  const getCurrentMatchdayResults = () => {
    if (!top2Data?.recent_results || !currentMatchday) return []
    return top2Data.recent_results.filter((result: any) => result.matchday === currentMatchday)
  }

  const top2Profit = top2Data?.profit_status?.top2_profit ?? top2Data?.historical_performance?.profit_loss
  const hasTop2Profit = typeof top2Profit === 'number'
  
  const isDailyTargetReached = false
  const isStopLossReached = false

  if (loading) return <div className="text-center py-10 flex flex-col items-center justify-center"><Loader2 className="w-8 h-8 animate-spin text-blue-500 mb-4" /> Chargement du Centre de Commande...</div>

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
        {/* COMMENTÉ - Titre Elite 5
        <div>
          <h1 className="text-3xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-amber-400 to-yellow-500">
            🏆 Elite 5 — Prédictions Ultra-Sûres
          </h1>
          <div className="flex items-center space-x-4 mt-2">
            <p className="text-gray-400">5 paris par saison • Cote &gt; 2.00 • Quasi-certitude</p>
        */}
        {/* FIN COMMENTAIRE - Titre Elite 5 */}
        <div>
          <h1 className="text-3xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-purple-500">
            📊 Centre de Commande
          </h1>
          <div className="flex items-center space-x-4 mt-2">
            <p className="text-gray-400">Tableau de bord prédictions</p>
            {overview?.season?.progress && (
              <span className="px-3 py-1 bg-gray-800 border border-gray-700 rounded-full text-sm text-gray-300 font-medium flex items-center">
                <Calendar className="w-4 h-4 mr-2 text-blue-400" />
                J{overview.season.progress.completed_matchdays} / {overview.season.progress.total_matchdays}
                <span className="text-gray-500 ml-2">({overview.season.progress.progress_percent.toFixed(0)}%)</span>
              </span>
            )}
          </div>
        </div>
        <div className="flex items-center space-x-3">
          <button 
            onClick={handleScrapeResults} 
            disabled={scrapingResults} 
            className="flex items-center space-x-2 px-4 py-2 bg-green-600 hover:bg-green-500 rounded-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {scrapingResults ? <Loader2 className="w-4 h-4 animate-spin" /> : <RefreshCw className="w-4 h-4" />}
            <span>Sync Résultats</span>
          </button>
          <button 
            onClick={handleScrapeMatches} 
            disabled={scrapingMatches || (overview?.upcoming_matches && overview.upcoming_matches.length > 0)} 
            className="flex items-center space-x-2 px-4 py-2 bg-blue-600 hover:bg-blue-500 rounded-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            title={overview?.upcoming_matches && overview.upcoming_matches.length > 0 ? "Des prédictions sont en attente de résultats" : ""}
          >
            {scrapingMatches ? <Loader2 className="w-4 h-4 animate-spin" /> : <Zap className="w-4 h-4" />}
            <span>Sync Matchs</span>
          </button>
          <button 
            onClick={handleNewSeason} 
            disabled={creatingSeason} 
            className="flex items-center space-x-2 px-4 py-2 bg-purple-600 hover:bg-purple-500 rounded-lg transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {creatingSeason ? <Loader2 className="w-4 h-4 animate-spin" /> : <PlusCircle className="w-4 h-4" />}
            <span>Saison++</span>
          </button>
        </div>
      </div>

      {/* Calculateur de temps de match - En-tête */}
      <div className="relative flex items-center justify-center p-4 bg-gradient-to-r from-gray-800/60 via-gray-700/40 to-gray-800/60 rounded-xl border border-gray-600/30">
        {/* Gauche: M input + Calculer */}
        <div className="absolute left-4 flex items-center gap-3">
          <div className="flex items-center gap-2 bg-gray-800/80 px-3 py-1.5 rounded-lg border border-gray-700/50">
            <span className="text-sm text-gray-400 font-semibold">M</span>
            <input 
              type="number" 
              value={matchOffset}
              onChange={(e) => setMatchOffset(e.target.value)}
              className="w-14 bg-gray-900 border border-gray-600 rounded px-2 py-1 text-sm text-white text-center focus:outline-none focus:border-blue-500 focus:ring-1 focus:ring-blue-500/50 [appearance:textfield] [&::-webkit-outer-spin-button]:appearance-none [&::-webkit-inner-spin-button]:appearance-none"
            />
          </div>
          <button 
            onClick={calculateTarget}
            className="px-4 py-1.5 bg-gradient-to-r from-blue-600 to-blue-500 hover:from-blue-500 hover:to-blue-400 text-sm font-bold rounded-lg transition-all shadow-lg shadow-blue-500/20 hover:shadow-blue-500/30"
          >
            Calculer
          </button>
        </div>

        {/* Centre: Date et Heure - parfaitement au milieu */}
        <div className="flex flex-col items-center">
          <span className="text-xs text-gray-400 font-medium">
            {currentTime.toLocaleDateString('fr-FR', { weekday: 'long', day: 'numeric', month: 'long' })}
          </span>
          <span className="text-lg font-mono text-blue-400 bg-gray-900/50 px-4 py-1 rounded-lg border border-gray-700">
            {currentTime.toLocaleTimeString('fr-FR')}
          </span>
        </div>

        {/* Droite: Reset + Résultats */}
        <div className="absolute right-4 flex items-center gap-3">
          <button 
            onClick={resetTarget}
            className="px-4 py-1.5 bg-gray-700 hover:bg-gray-600 text-sm font-bold rounded-lg transition-colors border border-gray-600"
          >
            Reset
          </button>
          
          {targetTime && (
            <div className="flex items-center gap-4 bg-gray-800/60 px-4 py-2 rounded-lg border border-gray-700/50">
              <div className="text-center">
                <div className="text-[10px] text-gray-500 uppercase tracking-wider font-medium">Heure Résultat</div>
                <div className="text-base font-bold text-green-400 font-mono">{targetTime.toLocaleTimeString('fr-FR')}</div>
              </div>
              <div className="w-px h-10 bg-gray-700"></div>
              <div className="text-center">
                <div className="text-[10px] text-gray-500 uppercase tracking-wider font-medium">Compte à Rebours</div>
                <div className="flex items-center gap-2">
                  <div className={`text-base font-mono font-bold ${countdown === 0 && targetTime ? 'text-yellow-400 animate-bounce' : countdown < 30 ? 'text-red-500 animate-pulse' : 'text-blue-400'}`}>
                    {formatCountdown(countdown)}
                  </div>
                  {isAlarmRinging && (
                    <button 
                      onClick={stopAlarm}
                      className="bg-red-600 hover:bg-red-500 text-[10px] px-2 py-0.5 rounded font-bold animate-pulse"
                    >
                      STOP
                    </button>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Frise chronologique J1-J38 - Historique des modes */}
      {modeHistory.length > 0 && (
        <div className="mt-4 p-4 bg-gradient-to-r from-gray-900/80 to-gray-800/50 rounded-xl border border-gray-700/50">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-bold text-gray-300">Frise Mode J1-J38</h3>
            <div className="flex items-center gap-4 text-xs">
              <div className="flex items-center gap-1.5">
                <div className="w-3 h-3 rounded bg-blue-500"></div>
                <span className="text-gray-400">M1</span>
              </div>
              <div className="flex items-center gap-1.5">
                <div className="w-3 h-3 rounded bg-orange-500"></div>
                <span className="text-gray-400">M2</span>
              </div>
            </div>
          </div>
          
          {/* Légende */}
          <div className="text-[10px] text-gray-500 mb-2">
            <span className="text-gray-400">Meilleur mode</span> = celui qui aurait donné le meilleur résultat cette journée
            <span className="mx-2">•</span>
            <span className="text-red-400">0/2 rouge</span> = les 2 modes échouent
          </div>
          
          {/* Grille fixe pour 38 journées - 2 lignes de 19 */}
          <div className="grid grid-cols-[repeat(19,minmax(0,1fr))] gap-0.5">
            {modeHistory.map((md: any) => {
              const bestModeLabel = md.best_mode === 1 ? 'M1' : md.best_mode === 2 ? 'M2' : md.best_mode === 0 ? 'EG' : ''
              const bestModeResult = md.best_result ?? null
              const hasResult = md.completed && bestModeResult && bestModeResult !== '-'
              const isBothFailed = hasResult && bestModeResult === '0/2' && md.best_mode === 0
              
              return (
                <div
                  key={md.matchday}
                  className={`w-full aspect-square rounded flex flex-col items-center justify-center text-[9px] font-bold transition-all ${
                    !md.completed ? 'opacity-20 bg-gray-800/40' :
                    isBothFailed ? 'bg-red-900/30 ring-2 ring-red-500/70' :
                    md.best_mode === 1 ? 'bg-blue-500/30 ring-1 ring-blue-500/50' :
                    md.best_mode === 2 ? 'bg-orange-500/30 ring-1 ring-orange-500/50' :
                    md.best_mode === 0 ? 'bg-gray-700/40 ring-1 ring-gray-600/40' :
                    'bg-gray-800/40'
                  }`}
                  title={md.completed ?
                    `J${md.matchday}: Meilleur ${bestModeLabel}${bestModeResult ? ` → ${bestModeResult}` : ''}` :
                    `J${md.matchday}: Non jouée`}
                >
                  <span className="text-gray-400 text-[8px]">{md.matchday}</span>
                  {md.completed && hasResult && (
                    <>
                      {/* Résultat du meilleur mode */}
                      <span className={`font-bold ${
                        bestModeResult === '2/2' ? 'text-green-400' :
                        bestModeResult?.startsWith('1') ? 'text-yellow-400' :
                        'text-red-400'
                      }`}>
                        {bestModeResult}
                      </span>
                      {/* Label du meilleur mode */}
                      <span className={`text-[7px] ${
                        isBothFailed ? 'text-red-400' :
                        md.best_mode === 1 ? 'text-blue-400' : 
                        md.best_mode === 2 ? 'text-orange-400' : 
                        'text-gray-300'
                      }`}>
                        {bestModeLabel}
                      </span>
                    </>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}

      {/* Progress bar for predictions */}
      {predictionProgress && (
        <div className="fixed bottom-4 right-4 z-50 w-80 bg-gray-800/95 rounded-lg border border-gray-700 shadow-xl p-3">
          <div className="flex justify-between items-center mb-2">
            <span className="text-sm text-gray-300">Génération prédictions...</span>
            <span className="text-xs font-bold text-blue-400">{predictionProgress.count} / {predictionProgress.total}</span>
          </div>
          <div className="h-2 w-full bg-gray-700 rounded-full overflow-hidden">
            <div 
              className="h-full bg-gradient-to-r from-blue-600 to-blue-400 transition-all duration-300" 
              style={{ width: `${(predictionProgress.count / predictionProgress.total) * 100}%` }}
            ></div>
          </div>
        </div>
      )}


      {/* ═══════════ ELITE SLOTS TRACKER ═══════════ */}
      {/* COMMENTÉ - Slots Elite
      <div className="bg-gradient-to-r from-amber-900/30 via-yellow-900/20 to-amber-900/30 backdrop-blur border border-amber-700/50 p-6 rounded-xl shadow-lg">
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-xl font-bold flex items-center text-amber-300">
            <Trophy className="w-6 h-6 mr-2" />
            Slots Elite — Saison {overview?.season?.number}
          </h2>
          <div className="flex items-center space-x-2">
            <span className="text-3xl font-black text-white">{slotsUsed}</span>
            <span className="text-gray-400 text-lg">/</span>
            <span className="text-xl font-bold text-gray-400">{slotsMax}</span>
            <span className="text-sm text-gray-500 ml-2">utilisés</span>
          </div>
        </div>
        
        <div className="grid grid-cols-5 gap-3 mb-4">
          {[0, 1, 2, 3, 4].map((idx) => {
            const ep = elite?.elite_predictions?.[idx]
            const isUsed = !!ep
            const isPending = isUsed && ep.actual_result === null
            const isCorrect = isUsed && ep.is_correct === true
            const isWrong = isUsed && ep.is_correct === false

            return (
              <div 
                key={idx}
                className={`p-3 rounded-lg border-2 transition-all ${
                  isCorrect ? 'bg-green-900/40 border-green-500 shadow-green-500/20 shadow-lg' :
                  isWrong ? 'bg-red-900/40 border-red-500 shadow-red-500/20 shadow-lg' :
                  isPending ? 'bg-amber-900/30 border-amber-500 animate-pulse shadow-amber-500/20 shadow-lg' :
                  'bg-gray-800/50 border-gray-700 border-dashed'
                }`}
              >
                <div className="text-center">
                  <div className="text-xs text-gray-500 mb-1 font-medium">Slot #{idx + 1}</div>
                  {isUsed ? (
                    <>
                      <div className="text-xs font-bold text-white truncate" title={`${ep.home_team} vs ${ep.away_team}`}>
                        {ep.home_team?.split(' ')[0]} vs {ep.away_team?.split(' ')[0]}
                      </div>
                      <div className="mt-1">
                        <span className={`inline-block px-2 py-0.5 rounded text-xs font-black text-white ${
                          ep.predicted_result === 'V' ? 'bg-green-600' : 
                          ep.predicted_result === 'N' ? 'bg-yellow-600' : 'bg-red-600'
                        }`}>
                          {ep.predicted_result === 'V' ? '1' : ep.predicted_result === 'N' ? 'X' : '2'} @{ep.odds?.toFixed(2)}
                        </span>
                      </div>
                      <div className="text-xs text-gray-400 mt-1">J{ep.matchday}</div>
                      {isPending && <div className="text-xs text-amber-400 mt-1 font-bold">⏳ En attente</div>}
                      {isCorrect && <div className="text-xs text-green-400 mt-1 font-bold">✅ +{ep.profit_loss?.toFixed(0)} Ar</div>}
                      {isWrong && <div className="text-xs text-red-400 mt-1 font-bold">❌ {ep.profit_loss?.toFixed(0)} Ar</div>}
                    </>
                  ) : (
                    <>
                      <Lock className="w-5 h-5 mx-auto text-gray-600 my-1" />
                      <div className="text-xs text-gray-600">Disponible</div>
                    </>
                  )}
                </div>
              </div>
            )
          })}
        </div>
        
        <div className="flex items-center justify-between text-sm">
          <div className="flex items-center space-x-4">
            <span className="text-gray-400">
              {elite?.candidates_rejected || 0} matchs analysés et rejetés ce saison
            </span>
          </div>
          <div className="flex items-center space-x-3">
            {elite?.verified_count > 0 && (
              <span className={`px-3 py-1 rounded-full text-xs font-bold ${
                (elite.accuracy || 0) >= 0.6 ? 'bg-green-900/50 border border-green-600 text-green-300' : 'bg-red-900/50 border border-red-600 text-red-300'
              }`}>
                Précision: {((elite.accuracy || 0) * 100).toFixed(0)}%
              </span>
            )}
            {elite?.total_profit !== undefined && elite?.total_profit !== 0 && (
              <span className={`px-3 py-1 rounded-full text-xs font-bold ${
                elite.total_profit >= 0 ? 'bg-green-900/50 border border-green-600 text-green-300' : 'bg-red-900/50 border border-red-600 text-red-300'
              }`}>
                P/L: {elite.total_profit >= 0 ? '+' : ''}{elite.total_profit?.toFixed(0)} Ar
              </span>
            )}
          </div>
        </div>
      </div>
      */}
      {/* FIN COMMENTAIRE - Slots Elite */}

      {/* ═══════════ MAIN CONTENT ═══════════ */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">

        {/* Colonne 1: Matchs à Venir + Analyse Moteur */}
        <div className="bg-gray-800/80 backdrop-blur border border-gray-700 p-5 rounded-xl">
          <h2 className="text-lg font-bold mb-4 flex items-center justify-between">
            <div className="flex items-center">
              <Target className="w-5 h-5 mr-2 text-yellow-400" />
              Matchs à Venir + Analyse ({overview?.upcoming_matches?.length || 0})
            </div>
            <div className="flex items-center gap-3">
              <span className="text-sm font-mono text-blue-400 bg-gray-900/50 px-2 py-1 rounded border border-gray-700">
                {currentTime.toLocaleTimeString('fr-FR')}
              </span>
            </div>
          </h2>

          <div className="space-y-3">
            {(!overview?.upcoming_matches || overview.upcoming_matches.length === 0) ? (
              <p className="text-gray-500 text-center py-4">Aucun match, cliquez sur Sync Matchs.</p>
            ) : (
              overview.upcoming_matches.slice(0, 10).map((match: any) => {
                // Find corresponding prediction for this match
                const prediction = overview?.all_predictions?.find((p: any) => p.id === match.id)
                return (
                  <div key={match.id} className={`flex justify-between items-center p-3 rounded-lg border transition-colors ${prediction?.is_elite
                      ? 'bg-amber-900/20 border-amber-600/50'
                      : 'bg-gray-900/50 border-gray-700/50'
                    }`}>
                    <div>
                      <div className="flex items-center space-x-2">
                        <span className="font-medium text-gray-300">{match.home_team}</span>
                        <span className="text-gray-600 text-xs">vs</span>
                        <span className="font-medium text-gray-300">{match.away_team}</span>
                      </div>
                      <span className="text-xs text-gray-500">J{match.matchday}</span>
                    </div>
                    <div className="flex flex-col items-end space-y-1">
                      <div className="flex items-center space-x-1">
                        <span className="px-2 py-1 rounded bg-gray-800 border border-gray-700 text-xs font-mono text-gray-300"><span className="text-gray-500 mr-1">1</span>{match.odds?.home?.toFixed(2)}</span>
                        <span className="px-2 py-1 rounded bg-gray-800 border border-gray-700 text-xs font-mono text-gray-300"><span className="text-gray-500 mr-1">X</span>{match.odds?.draw?.toFixed(2)}</span>
                        <span className="px-2 py-1 rounded bg-gray-800 border border-gray-700 text-xs font-mono text-gray-300"><span className="text-gray-500 mr-1">2</span>{match.odds?.away?.toFixed(2)}</span>
                      </div>
                      {prediction && (
                        <span className={`px-3 py-1 rounded text-sm font-bold text-white shadow-lg ${prediction.predicted_result === 'V' ? 'bg-gradient-to-r from-green-600 to-green-500' :
                            prediction.predicted_result === 'N' ? 'bg-gradient-to-r from-yellow-600 to-yellow-500' : 'bg-gradient-to-r from-red-600 to-red-500'
                          }`}>
                          {prediction.predicted_result === 'V' ? '1' : prediction.predicted_result === 'N' ? 'X' : '2'}
                        </span>
                      )}
                    </div>
                  </div>
                )
              })
            )}
          </div>
        </div>

        {/* Colonne 2: Top 2 Prédictions (confiance élevée + cote > 2) */}
        <div className="bg-gray-800/80 backdrop-blur border p-5 rounded-xl border-gray-700">
          <h2 className="text-lg font-bold mb-4 flex items-center">
            <Crosshair className="w-5 h-5 mr-2 text-purple-400" />
            <span>
              Top 2 ({top2Data?.current_top2?.length || 0})
            </span>
            {/* Indicateur Mode Observation */}
            {top2Data?.is_observation_mode && (
              <span className="ml-3 px-3 py-1 rounded text-xs font-bold bg-yellow-900/50 border border-yellow-500/50 text-yellow-300">
                ⏳ PHASE OBSERVATION
              </span>
            )}
            {!top2Data?.is_observation_mode && hasTop2Profit && (
              <span className={`ml-3 px-2 py-1 rounded text-xs font-bold ${(top2Profit as number) >= 0
                  ? 'bg-green-900/50 border border-green-600 text-green-300'
                  : 'bg-red-900/50 border border-red-600 text-red-300'
                }`}>
                P/L Saison: {(top2Profit as number) >= 0 ? '+' : ''}{(top2Profit as number).toFixed(0)} Ar
              </span>
            )}
            {/* Indicateur de rotation */}
            {!top2Data?.is_observation_mode && top2Data?.rotation_status && (
              <span className={`ml-3 px-2 py-1 rounded text-xs font-bold ${top2Data.rotation_status.is_using_alternative
                  ? 'bg-cyan-900/50 border border-cyan-500/50 text-cyan-300'
                  : 'bg-purple-900/50 border border-purple-500/50 text-purple-300'
                }`}>
                {top2Data.rotation_status.is_using_alternative ? 'ALTERNATIVE' : 'TOP 2 SIMPLE'}
              </span>
            )}
          </h2>

          {/* MODE OBSERVATION - Affichage spécial avant J20 */}
          {top2Data?.is_observation_mode && (
            <div className={`mb-4 p-5 rounded-xl shadow-lg border-2 ${
              top2Data?.score_diff_too_low 
                ? 'bg-gradient-to-br from-red-900/30 via-orange-900/20 to-red-900/30 border-red-500/50' 
                : 'bg-gradient-to-br from-yellow-900/30 via-amber-900/20 to-yellow-900/30 border-yellow-500/50'
            }`}>
              <div className="flex items-center gap-4 mb-4">
                <div className={`w-12 h-12 rounded-full flex items-center justify-center border ${
                  top2Data?.score_diff_too_low 
                    ? 'bg-red-500/20 border-red-500/50' 
                    : 'bg-yellow-500/20 border-yellow-500/50'
                }`}>
                  <span className="text-2xl">{top2Data?.score_diff_too_low ? '🔒' : '⏳'}</span>
                </div>
                <div>
                  <div className={`font-black text-lg uppercase tracking-wide ${
                    top2Data?.score_diff_too_low ? 'text-red-400' : 'text-yellow-400'
                  }`}>
                    {top2Data?.score_diff_too_low ? 'Top 2 Bloqué — Scores Trop Proches' : 'Phase Observation'}
                  </div>
                  <div className={`text-sm ${top2Data?.observation_progress?.is_fraud ? 'text-red-500 font-black animate-pulse' : top2Data?.score_diff_too_low ? 'text-red-200/80' : 'text-yellow-200/80'}`}>
                    {top2Data?.observation_progress?.is_fraud
                      ? "🛑 FRAUDE DÉTECTÉE : Données identiques à une ancienne saison. Système bloqué."
                      : top2Data?.score_diff_too_low 
                      ? `Attendre le nouveau tour pendant phase observation (Différence < ${top2Data?.observation_progress?.min_score_difference ?? 35} pts).`
                      : 'Top 2 sera activé après 20 journées complétées'}
                  </div>
                </div>
              </div>
              
              {/* Progress bar journées */}
              <div className="mb-3">
                <div className="flex justify-between text-xs text-yellow-300 mb-1">
                  <span>Progression Journées</span>
                  <span>{top2Data?.observation_progress?.completed_matchdays || 0} / {top2Data?.observation_progress?.required_matchdays || 20} journées</span>
                </div>
                <div className="h-3 bg-gray-800 rounded-full overflow-hidden border border-yellow-500/30">
                  <div 
                    className="h-full bg-gradient-to-r from-yellow-600 to-amber-500 transition-all duration-500"
                    style={{ width: `${((top2Data?.observation_progress?.completed_matchdays || 0) / (top2Data?.observation_progress?.required_matchdays || 20)) * 100}%` }}
                  ></div>
                </div>
              </div>

              {/* Score difference progress bar - toujours affichée */}
              {top2Data?.mode_analysis && (
                <div className="mb-3">
                  <div className="flex justify-between text-xs mb-1">
                    <span className={top2Data?.score_diff_too_low ? 'text-red-300' : 'text-green-300'}>
                      Écart Scores M1-M2
                    </span>
                    <span className={`font-bold ${
                      (top2Data?.observation_progress?.score_difference || 0) >= (top2Data?.observation_progress?.min_score_difference ?? 0)
                        ? 'text-green-400' : 'text-red-400'
                    }`}>
                      {top2Data?.observation_progress?.score_difference ?? top2Data?.mode_analysis?.score_difference ?? 0} / {top2Data?.observation_progress?.min_score_difference ?? 0} minimum
                    </span>
                  </div>
                  <div className="h-3 bg-gray-800 rounded-full overflow-hidden border border-gray-600/30">
                    <div 
                      className={`h-full transition-all duration-500 ${
                        (top2Data?.observation_progress?.score_difference || 0) >= (top2Data?.observation_progress?.min_score_difference ?? 0)
                          ? 'bg-gradient-to-r from-green-600 to-emerald-500'
                          : 'bg-gradient-to-r from-red-600 to-orange-500'
                      }`}
                      style={{ width: `${Math.min(100, ((top2Data?.observation_progress?.score_difference ?? top2Data?.mode_analysis?.score_difference ?? 0) / (top2Data?.observation_progress?.min_score_difference || 1)) * 100)}%` }}
                    ></div>
                  </div>
                </div>
              )}

              {/* Alert spécifique si score diff trop faible */}
              {top2Data?.score_diff_too_low && (
                <div className="mb-3 p-3 rounded-lg bg-red-900/30 border border-red-500/30 text-xs">
                  <div className="flex items-center gap-2 text-red-300 font-bold mb-1">
                    <span>🚫</span>
                    <span>CONDITION NON REMPLIE</span>
                  </div>
                  <div className="text-red-200/80">
                    {top2Data?.observation_progress?.is_fraud ? (
                      <span className="text-red-400 font-bold">
                        Les résultats entrés pour cette saison sont exactement identiques à ceux d'une saison précédente. 
                        Le système a détecté une tentative de contournement et restera bloqué jusqu'à ce qu'une VRAIE nouvelle saison soit commencée.
                      </span>
                    ) : (
                      <>
                        Les 20 journées sont complétées mais la différence de scores (M1 vs M2) est de seulement <span className="font-bold text-white">{top2Data?.observation_progress?.score_difference ?? top2Data?.mode_analysis?.score_difference ?? 0}</span> points.
                        Le minimum requis est <span className="font-bold text-white">{top2Data?.observation_progress?.min_score_difference ?? 35}</span>. <br/>
                        <span className="font-bold text-red-300">Veuillez attendre le nouveau tour pendant cette phase d'observation.</span>
                      </>
                    )}
                  </div>
                </div>
              )}
              
              <div className={`text-xs italic ${top2Data?.score_diff_too_low ? 'text-red-200/60' : 'text-yellow-200/60'}`}>
                ℹ️ {top2Data?.observation_progress?.message || "Observez les résultats sans parier. Les statistiques ne sont pas comptabilisées."}
              </div>
              
              {/* IA pilote le mode - pas d'analyse manuelle en observation */}
              <div className="mt-3 p-2 rounded-lg bg-purple-900/20 border border-purple-500/20">
                <div className="flex items-center gap-2 text-xs text-purple-300">
                  <span>🤖</span>
                  <span className="font-bold">ModeSequenceAI gère automatiquement le mode de prédiction</span>
                </div>
              </div>
            </div>
          )}

          {/* ModeSequenceAI - Toujours affiché, même quand is_ai_skip */}
          {top2Data && (
            <div className="mb-3 p-3 rounded-xl bg-gray-900/60 border border-gray-700/50">
              {(() => {
                const nTransform = top2Data.selector_stats?.n_transformation
                const currentMode = nTransform?.mode_type || 1
                // Extraire ai_confidence depuis n_transformation OU depuis ai_skip_reason
                const aiConfidence: number | null =
                  nTransform?.ai_confidence != null
                    ? nTransform.ai_confidence
                    : top2Data.is_ai_skip
                    ? (() => {
                        // Parser le % depuis ai_skip_reason: "...XX% <= 60%..."
                        const m = (top2Data.ai_skip_reason || '').match(/(\d+)%/)
                        return m ? parseInt(m[1]) / 100 : 0.5
                      })()
                    : null
                const targetMode = nTransform?.mode === 'INVERTED' ? 'MODE V' : 'MODE N'

                return (
                  <div className="flex items-center justify-between gap-2 flex-wrap">
                    {/* Badge IA & Mode sélectionné */}
                    <div className="flex items-center gap-2">
                      <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-purple-500/15 border border-purple-500/30 text-purple-300 font-bold text-xs">
                        <span>🤖</span>
                        <span>ModeSequenceAI</span>
                      </div>
                      {nTransform && (
                        <>
                          <div className={`px-2.5 py-1 rounded-md text-xs font-bold border ${
                            currentMode === 1
                              ? 'bg-blue-500/20 text-blue-300 border-blue-500/30'
                              : 'bg-orange-500/20 text-orange-300 border-orange-500/30'
                          }`}>
                            Mode {currentMode}
                          </div>
                          <div className={`px-2.5 py-1 rounded-md text-xs font-bold border ${
                            nTransform?.mode === 'INVERTED'
                              ? 'bg-orange-500/15 text-orange-400 border-orange-500/30'
                              : 'bg-green-500/15 text-green-400 border-green-500/30'
                          }`}>
                            {targetMode}
                          </div>
                        </>
                      )}
                      {/* Badge SKIP si IA a stoppé */}
                      {top2Data.is_ai_skip && (
                        <div className="px-2.5 py-1 rounded-md text-xs font-bold border bg-yellow-500/15 text-yellow-400 border-yellow-500/30">
                          ⏸ PAUSE
                        </div>
                      )}
                    </div>

                    {/* Confiance IA — toujours affichée */}
                    {aiConfidence != null && (
                      <div className="flex items-center gap-1.5 text-xs">
                        <span className="text-gray-400">Confiance IA :</span>
                        <span className={`px-2 py-0.5 rounded text-xs font-bold border ${
                          aiConfidence >= 0.8
                            ? 'bg-green-500/20 text-green-300 border-green-500/30'
                            : aiConfidence > 0.6
                            ? 'bg-yellow-500/20 text-yellow-300 border-yellow-500/30'
                            : 'bg-red-500/20 text-red-300 border-red-500/30'
                        }`}>
                          {(aiConfidence * 100).toFixed(0)}%
                        </span>
                      </div>
                    )}
                  </div>
                )
              })()}
            </div>
          )}

          {/* Rotation Status Indicator */}
          {top2Data?.rotation_status && (
            <div className="mb-3 p-2 rounded-lg bg-gray-900/50 border border-gray-700/50 text-xs">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="text-gray-400">Rotation:</span>
                  <span className={`font-bold ${top2Data.rotation_status.is_using_alternative ? 'text-cyan-400' : 'text-purple-400'}`}>
                    {top2Data.rotation_status.current_state === 'alternative' ? 'Top 2 Probas' : 'Top 2 Simple'}
                  </span>
                  <span className="text-gray-500">·</span>
                  <span className="text-gray-400">
                    Bascules: <span className="text-white font-bold">{top2Data.rotation_status.total_switches}</span>
                  </span>
                </div>
                {top2Data.rotation_status.consecutive_zero_two > 0 && (
                  <span className="px-2 py-0.5 rounded bg-red-900/50 text-red-300 font-bold">
                    0/2 consécutifs: {top2Data.rotation_status.consecutive_zero_two}
                  </span>
                )}
              </div>
            </div>
          )}


          {/* Target reached notification - Saison normale (non-daily) success only */}
          {!isDailyTargetReached && top2Data?.is_success_target && ['season', 'absolute_cap', 'recovery_stop'].includes(top2Data?.target_status?.type) && (
            <div className="mb-4 p-5 rounded-xl bg-gradient-to-br from-green-600/30 via-emerald-600/20 to-green-900/40 border-2 border-green-500 shadow-[0_0_20px_rgba(34,197,94,0.3)] animate-in fade-in zoom-in duration-500">
              <div className="flex items-center justify-between gap-4">
                <div className="flex items-center gap-4">
                  <div className="w-14 h-14 bg-green-500 rounded-full flex items-center justify-center shadow-lg shadow-green-500/50 animate-bounce">
                    <span className="text-3xl">🏆</span>
                  </div>
                  <div>
                    <div className="text-green-400 font-black text-2xl tracking-tight uppercase">
                      Objectif Atteint !
                    </div>
                    <div className="text-green-100 text-base font-medium opacity-90 mt-1">
                      Profit Saison: <span className="text-white font-bold text-lg">{(top2Profit as number) > 0 ? '+' : ''}{hasTop2Profit ? (top2Profit as number).toFixed(0) : ''} Ar</span>. Top 2 actif en continu.
                    </div>
                  </div>
                </div>
                <button
                  onClick={handleNewSeason}
                  disabled={creatingSeason}
                  className="px-6 py-3 font-black rounded-xl transition-all shadow-lg flex items-center gap-2 border bg-green-500 hover:bg-green-400 text-white hover:scale-105 active:scale-95 shadow-green-500/30 border-green-300/30"
                >
                  {creatingSeason ? <Loader2 className="w-5 h-5 animate-spin" /> : <PlusCircle className="w-5 h-5" />}
                  NOUVELLE SAISON
                </button>
              </div>
            </div>
          )}


          {/* Stop-loss reached notification - Toast persistant */}
          {isStopLossReached && (
            <div className="mb-3 p-4 rounded-lg bg-gradient-to-r from-red-900/50 to-orange-900/30 border-2 border-red-500 shadow-lg shadow-red-500/20">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-3">
                  <span className="text-3xl">🛑</span>
                  <div>
                    <div className="text-red-300 font-bold text-lg">
                      STOP-LOSS ACTIVÉ
                    </div>
                    <div className="text-red-200 text-sm mt-1">
                      Profit ≤ {top2Data?.stop_loss_status?.stop_loss ?? -5000} Ar. Top 2 fermé par précaution.
                    </div>
                  </div>
                </div>
                <button
                  onClick={handleNewSeason}
                  disabled={creatingSeason}
                  className="px-4 py-2 bg-red-600 hover:bg-red-500 text-white font-bold rounded-lg transition-colors text-sm flex items-center gap-2"
                >
                  {creatingSeason && <Loader2 className="w-4 h-4 animate-spin" />}
                  Nouvelle Saison
                </button>
              </div>
            </div>
          )}

          <div className="space-y-3">
            {/* Si confiance IA <= 60% : pas de Top 2, alerte de sécurité */}
            {top2Data?.is_ai_skip ? (
              <div className="p-4 rounded-xl bg-yellow-500/10 border border-yellow-500/30 text-center">
                <div className="text-yellow-400 font-bold text-sm flex items-center justify-center gap-2 mb-1">
                  <span>🛡️</span>
                  <span>JOURNÉE SKIPPÉE PAR L'IA</span>
                </div>
                <div className="text-gray-300 text-xs">
                  {top2Data.ai_skip_reason || "Confiance IA ≤ 60% : risque d'erreur trop élevé, aucun Top 2 sélectionné par mesure de sécurité."}
                </div>
              </div>
            ) : top2Data?.current_top2 && top2Data.current_top2.length > 0 ? (
              top2Data.current_top2.map((prediction: any, idx: number) => (
                <div key={idx} className={`flex justify-between items-center p-3 rounded-lg border ${prediction.is_recovery
                    ? 'bg-gradient-to-r from-orange-900/40 to-gray-800/50 border-orange-500/50'
                    : 'bg-gradient-to-r from-purple-900/30 to-gray-800/50 border-purple-500/30'
                  }`}>
                  <div>
                    <div className="flex items-center space-x-2">
                      <span className="font-medium text-gray-300">{prediction.home_team}</span>
                      <span className="text-gray-600 text-xs">vs</span>
                      <span className="font-medium text-gray-300">{prediction.away_team}</span>
                    </div>
                    <div className="flex items-center space-x-2 mt-1">
                      <span className="text-xs text-purple-400">J{prediction.matchday}</span>
                      <span className="text-xs text-gray-500">Ligne {prediction.line_position ?? '-'}</span>
                      {prediction.composite_score && (
                        <span className="text-xs text-blue-400">
                          Score: {(prediction.composite_score * 100).toFixed(0)}%
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="flex flex-col items-end space-y-1">
                    <span className={`px-3 py-1 rounded text-sm font-bold text-white ${prediction.predicted_result === 'V' ? 'bg-green-600/80' :
                        prediction.predicted_result === 'N' ? 'bg-yellow-600/80' : 'bg-red-600/80'
                      }`}>
                      {prediction.predicted_result === 'V' ? '1' : prediction.predicted_result === 'N' ? 'X' : '2'} @ {prediction.odds.predicted_odds?.toFixed(2)}
                    </span>
                    {(typeof prediction.ml_probability === 'number') && (
                      <div className="text-[11px] text-gray-300">
                        Fiabilité historique: <span className="font-bold text-white">{(prediction.ml_probability * 100).toFixed(1)}%</span>
                        {typeof prediction.pair_risk?.p_at_least_one === 'number' && (
                          <span className="text-gray-400">
                            {' '}· P(≥1/2): <span className="font-bold text-white">{(prediction.pair_risk.p_at_least_one * 100).toFixed(0)}%</span>
                            {' '}· P(0/2): <span className="font-bold text-white">{(prediction.pair_risk.p_zero_of_two * 100).toFixed(0)}%</span>
                          </span>
                        )}
                      </div>
                    )}
                    <span className={`text-xs font-bold mt-1 ${prediction.is_recovery ? 'text-orange-400' : prediction.is_alternative ? 'text-cyan-400' : 'text-purple-400'}`}>
                      {prediction.is_recovery ? 'RECOVERY' : prediction.is_alternative ? 'ALTERNATIVE' : 'TOP 2 SIMPLE'}
                    </span>
                  </div>
                </div>
              ))
            ) : (
              <div className="text-center py-4">
                {top2Data?.top2_profile?.allow_fallback === false ? (
                  <div className="text-yellow-200 text-sm font-semibold">
                    NE PAS PARIER (aucune opportunité A+)
                  </div>
                ) : top2Data?.is_stopped ? (
                  <div className="space-y-1">
                    <p className={`text-sm font-semibold ${top2Data?.is_paused ? 'text-yellow-300' : 'text-red-300'}`}>
                      {top2Data?.is_paused ? '⏸️ PAUSE Top 2' : '🛑 Top 2 ARRÊTÉ'}
                    </p>
                    <p className="text-gray-400 text-xs">
                      {top2Data?.stop_reason || top2Data?.pause_reason || 'Arrêt automatique.'}
                    </p>
                  </div>
                ) : (
                  <p className="text-gray-500 italic">
                    {top2Data?.empty_reason || (top2Data?.target_reached
                      ? (top2Data?.target_status?.message || "Le moteur Top 2 est suspendu car l'objectif de profit a été atteint.")
                      : "Aucune prédiction Top 2 disponible pour les matchs à venir.")}
                  </p>
                )}
                <div className="text-xs text-gray-500 mt-2">
                  {top2Data?.is_stopped
                    ? "Le Top 2 est suspendu jusqu'à la prochaine saison ou la fin de la pause."
                    : "Le système ne propose des matchs que si les seuils sont respectés."}
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Colonne 3: Derniers Résultats */}
        <div className="bg-gray-800/80 backdrop-blur border border-gray-700 p-5 rounded-xl">
          <h2 className="text-lg font-bold mb-4 flex items-center">
            <Activity className="w-5 h-5 mr-2 text-blue-400" />
            Vérité Terrain (Derniers Résultats)
            {top2Data?.current_top2 && top2Data.current_top2.length > 0 && (
              <span className="ml-2 text-xs text-green-400">(équipes Top 2 en vert)</span>
            )}
          </h2>
          <div className="space-y-3">
            {(!overview?.recent_results || overview.recent_results.length === 0) ? (
              <p className="text-gray-500 text-center py-4">Aucun résultat récent</p>
            ) : (
              (() => {
                // Extraire les équipes du Top 2 actuel (normaliser les noms)
                const top2Teams = new Set<string>()
                
                if (top2Data?.current_top2 && Array.isArray(top2Data.current_top2)) {
                  top2Data.current_top2.forEach((sel: any) => {
                    if (sel.home_team) top2Teams.add(sel.home_team.toLowerCase().trim())
                    if (sel.away_team) top2Teams.add(sel.away_team.toLowerCase().trim())
                  })
                }
                
                return overview.recent_results.slice(0, 10).map((match: any) => {
                  // Normaliser les noms pour la comparaison
                  const homeKey = match.home_team?.toLowerCase().trim() || ''
                  const awayKey = match.away_team?.toLowerCase().trim() || ''
                  const isHomeInTop2 = top2Teams.has(homeKey)
                  const isAwayInTop2 = top2Teams.has(awayKey)
                  
                  return (
                    <div key={match.id} className={`flex justify-between items-center p-3 rounded-lg border transition-colors ${
                      (isHomeInTop2 || isAwayInTop2) ? 'bg-green-900/20 border-green-700/50' : 'bg-gray-900/50 border-gray-700/50 hover:bg-gray-750'
                    }`}>
                      <div>
                        <div className="flex items-center space-x-2">
                          <span className={`font-medium ${isHomeInTop2 ? 'text-green-400 font-bold' : 'text-gray-300'}`}>{match.home_team}</span>
                          <span className="text-gray-600 text-xs">vs</span>
                          <span className={`font-medium ${isAwayInTop2 ? 'text-green-400 font-bold' : 'text-gray-300'}`}>{match.away_team}</span>
                        </div>
                        <span className="text-xs text-gray-500">Matchday {match.matchday}</span>
                      </div>
                      <div className="flex items-center space-x-3">
                        <span className="font-black text-lg text-white">{match.score}</span>
                        <span className={`w-8 h-8 flex items-center justify-center rounded font-black text-white ${match.result === 'V' ? 'bg-green-600/80' : match.result === 'N' ? 'bg-yellow-600/80' : 'bg-red-600/80'}`}>
                          {match.result === 'V' ? '1' : match.result === 'N' ? 'X' : '2'}
                        </span>
                      </div>
                    </div>
                  )
                })
              })()
            )}
          </div>
        </div>
      </div>

      {/* Section Top 2 - Courbe de performance et résultats - CACHÉE en mode observation */}
      {!top2Data?.is_observation_mode && (
        <div className="bg-gray-800/80 backdrop-blur border border-gray-700 p-5 rounded-xl">
          <h2 className="text-lg font-bold mb-4 flex items-center">
            <Crosshair className="w-5 h-5 mr-2 text-purple-400" />
            Performance Top 2 - Courbe et Derniers Résultats
          </h2>

          <div className="text-xs text-gray-400 mb-4">
            Basé sur les résultats historiques du Top 2 (filtres stricts, sans fallback)
          </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Courbe de performance */}
          <div className="bg-gray-900/50 p-4 rounded-lg border border-gray-700/50">
            <h3 className="text-md font-semibold mb-3 text-purple-300">Courbe de Performance</h3>
            {top2Data?.recent_results && top2Data.recent_results.length > 0 ? (
              <div className="space-y-2">
                {/* Trading-style Cumulative Performance Candlestick Chart */}
                <div className="relative rounded border border-gray-800/80 mt-2 hover:border-gray-700 transition-colors bg-[#0a0a0c]">
                  <div className="overflow-visible">
                    <div className="relative flex items-end h-48 p-2 pt-10 w-full">
                      {/* Lignes de grille horizontales discrètes */}
                      <div className="absolute inset-0 flex flex-col justify-between pointer-events-none py-2 px-1">
                        {[1, 2, 3, 4].map(i => <div key={i} className="w-full border-t border-gray-800/50"></div>)}
                      </div>

                      {(() => {
                        // 1. Group by matchday - store both sum and detailed results
                        const matchdayMap = new Map<number, { profit_loss: number; results: any[] }>();
                        top2Data.recent_results.forEach((r: any) => {
                          const md = r.matchday;
                          if (!matchdayMap.has(md)) {
                            matchdayMap.set(md, { profit_loss: 0, results: [] });
                          }
                          const entry = matchdayMap.get(md)!;
                          entry.profit_loss += r.profit_loss || 0;
                          entry.results.push(r);
                        });

                        type Top2GroupedItem = {
                          matchday: number
                          profit_loss: number
                          startProfit: number
                          endProfit: number
                          results: any[]
                          wins: number
                          losses: number
                        }

                        // 2. Sort chronologically
                        const grouped: Top2GroupedItem[] = Array.from(matchdayMap.entries())
                          .map(([md, data]) => ({
                            matchday: Number(md),
                            profit_loss: Number(data.profit_loss) || 0,
                            startProfit: 0,
                            endProfit: 0,
                            results: data.results,
                            wins: data.results.filter((r: any) => r.is_correct).length,
                            losses: data.results.filter((r: any) => !r.is_correct).length,
                          }))
                          .sort((a, b) => a.matchday - b.matchday);

                        // 3. Compute cumulative anchored to backend-provided historical profit/loss
                        const finalBankroll = top2Data.historical_performance?.profit_loss || 0;
                        const totalRecentProfit = grouped.reduce((sum, r) => sum + r.profit_loss, 0);
                        let currentCumulative = finalBankroll - totalRecentProfit;

                        grouped.forEach(r => {
                          r.startProfit = currentCumulative;
                          currentCumulative += r.profit_loss;
                          r.endProfit = currentCumulative;
                        });

                        // 4. Show all matchdays of the season
                        const itemsToShow = grouped;
                        if (itemsToShow.length === 0) return null;

                        // Calculate dynamic bar width to fit all matchdays
                        const numMatchdays = itemsToShow.length;
                        const barWidth = numMatchdays > 0 ? Math.max(4, Math.min(24, Math.floor(100 / numMatchdays))) : 24;

                        // 5. Find Min/Max to scale
                        let minP = Math.min(...itemsToShow.map(r => Math.min(r.startProfit, r.endProfit)));
                        let maxP = Math.max(...itemsToShow.map(r => Math.max(r.startProfit, r.endProfit)));

                        // Add padding to chart
                        const padding = Math.max(1000, (maxP - minP) * 0.15);
                        minP -= padding;
                        maxP += padding;
                        const range = (maxP - minP) || 1000;

                        return itemsToShow.map((result: any, idx: number) => {
                          const isGain = result.profit_loss >= 0;

                          const bottomValue = Math.min(result.startProfit, result.endProfit);
                          const topValue = Math.max(result.startProfit, result.endProfit);

                          const bottomPercent = ((bottomValue - minP) / range) * 100;
                          // Ensure a min height of 1% so 0-profit days still show a small tick
                          let heightPercent = Math.max(1, ((topValue - bottomValue) / range) * 100);

                          // Fake tick wick (mèche du chandelier)
                          const wickH = Math.max(1, heightPercent + 6);
                          const wickB = bottomPercent - (wickH - heightPercent) / 2;

                          return (
                            <div key={idx} className="flex flex-col items-center justify-end relative h-full group z-10 shrink-0 cursor-crosshair" style={{ width: `${barWidth}px` }}>
                              {/* Mèche (wick) */}
                              <div
                                className={`absolute w-px transition-all ${isGain ? 'bg-[#00ff00]/60' : 'bg-[#ff0000]/60'}`}
                                style={{ bottom: `${wickB}%`, height: `${wickH}%` }}
                              ></div>

                              {/* Corps du chandelier */}
                              <div
                                className={`absolute w-full max-w-[14px] min-w-[6px] rounded-[1px] transition-all duration-300 ${isGain
                                    ? 'bg-[#00ff00] shadow-[0_0_8px_rgba(0,255,0,0.5)] border border-[#00ff00]'
                                    : 'bg-[#ff0000] shadow-[0_0_8px_rgba(255,0,0,0.5)] border border-[#ff0000]'
                                  }`}
                                style={{ bottom: `${bottomPercent}%`, height: `${heightPercent}%` }}
                              ></div>

                              {/* J Label shown on hover at bottom */}
                              <div className="absolute -bottom-6 text-[10px] text-gray-400 font-mono opacity-0 group-hover:opacity-100 transition-opacity">
                                J{result.matchday}
                              </div>

                              {/* Custom Trading Tooltip / Panel on hover */}
                              <div className="absolute bottom-full mb-2 left-1/2 -translate-x-1/2 opacity-0 group-hover:opacity-100 transition-all duration-200 z-[100] pointer-events-none w-max max-w-[280px]">
                                <div className="bg-[#111115] border border-gray-700 p-2 rounded shadow-[0_0_20px_rgba(0,0,0,0.8)] text-left">
                                  <div className="text-[10px] text-purple-400 font-bold border-b border-gray-800 pb-1 mb-1">
                                    JOURNEE J{result.matchday}
                                  </div>

                                  {/* Stats de la journee */}
                                  <div className="flex items-center gap-2 mb-1.5 text-[10px]">
                                    <span className="text-gray-400">{result.results.length} pred.</span>
                                    <span className="text-green-400">{result.wins} OK</span>
                                    <span className="text-red-400">{result.losses} KO</span>
                                  </div>

                                  {/* Gain de la journee */}
                                  <div className="text-white text-[11px] flex justify-between gap-4">
                                    <span className="text-gray-400">Gain journee:</span>
                                    <span className={`font-mono font-bold ${isGain ? 'text-[#00ff00]' : 'text-[#ff0000]'}`}>
                                      {isGain ? '+' : ''}{result.profit_loss} Ar
                                    </span>
                                  </div>

                                  {/* Total cumule */}
                                  <div className="text-white text-[11px] flex justify-between gap-4 mt-0.5">
                                    <span className="text-gray-400">Total cumule:</span>
                                    <span className={`font-mono font-bold ${result.endProfit >= 0 ? 'text-green-300' : 'text-red-300'}`}>
                                      {result.endProfit >= 0 ? '+' : ''}{result.endProfit} Ar
                                    </span>
                                  </div>

                                  {/* Details des matchs */}
                                  <div className="mt-2 pt-1.5 border-t border-gray-800">
                                    <div className="text-[9px] text-gray-500 mb-1">Details:</div>
                                    <div className="space-y-1 max-h-[60px] overflow-y-auto">
                                      {result.results.map((r: any, i: number) => {
                                        const predColor = r.predicted_result === 'V' ? 'bg-green-600' : r.predicted_result === 'N' ? 'bg-yellow-600' : 'bg-red-600';
                                        const predLabel = r.predicted_result === 'V' ? '1' : r.predicted_result === 'N' ? 'X' : '2';
                                        return (
                                          <div key={i} className="flex items-center justify-between text-[10px]">
                                            <span className="text-gray-300 truncate max-w-[100px]">
                                              {r.home_team?.split(' ')[0]} vs {r.away_team?.split(' ')[0]}
                                            </span>
                                            <div className="flex items-center gap-1">
                                              <span className={'px-1 rounded text-[9px] font-bold text-white ' + predColor}>
                                                {predLabel}
                                              </span>
                                              <span className={r.is_correct ? 'text-green-400' : 'text-red-400'}>
                                                {r.is_correct ? 'OK' : 'KO'}
                                              </span>
                                              <span className={'font-mono ' + (r.profit_loss >= 0 ? 'text-green-400' : 'text-red-400')}>
                                                {r.profit_loss >= 0 ? '+' : ''}{r.profit_loss}
                                              </span>
                                            </div>
                                          </div>
                                        );
                                      })}
                                    </div>
                                  </div>
                                </div>
                              </div>
                            </div>
                          );
                        });
                      })()}
                    </div>
                  </div>
                </div>

                <div className="flex items-center justify-between text-xs text-gray-400 mt-4">
                  <span className="bg-gray-800/80 px-2 py-1 rounded">Précision Globale: <span className="text-white font-bold">{((top2Data.historical_performance?.accuracy || 0) * 100).toFixed(0)}%</span></span>
                  <span className="bg-gray-800/80 px-2 py-1 rounded">ROI Global: <span className="text-white font-bold">{((top2Data.historical_performance?.roi || 0) * 100).toFixed(1)}%</span></span>
                </div>
              </div>
            ) : (
              <div className="text-center py-8 text-gray-500">
                Aucune donnée de performance disponible
              </div>
            )}
          </div>

          {/* Derniers résultats Top 2 - Navigation par journée */}
          <div className="bg-gray-900/50 p-4 rounded-lg border border-gray-700/50">
            <div className="flex items-center justify-between mb-3">
              <h3 className="text-md font-semibold text-purple-300">Prédictions Top 2 par Journée</h3>
              {currentMatchday && (
                <div className="flex items-center space-x-2">
                  <button
                    onClick={handlePrevMatchday}
                    disabled={availableMatchdays.indexOf(currentMatchday) >= availableMatchdays.length - 1}
                    className="p-1 rounded bg-gray-800 hover:bg-gray-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
                  >
                    <ChevronLeft className="w-4 h-4 text-gray-400" />
                  </button>
                  <span className="text-sm font-bold text-purple-400 min-w-[3rem] text-center">
                    J{currentMatchday}
                  </span>
                  <button
                    onClick={handleNextMatchday}
                    disabled={availableMatchdays.indexOf(currentMatchday) <= 0}
                    className="p-1 rounded bg-gray-800 hover:bg-gray-700 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
                  >
                    <ChevronRight className="w-4 h-4 text-gray-400" />
                  </button>
                </div>
              )}
            </div>
            <div className="space-y-2">
              {getCurrentMatchdayResults().length > 0 ? (
                getCurrentMatchdayResults().map((result: any, idx: number) => (
                  <div key={idx} className="flex justify-between items-center p-2 bg-gray-800/50 rounded border border-gray-700/30">
                    <div className="flex items-center space-x-2">
                      <span className={`w-2 h-2 rounded-full ${result.is_correct ? 'bg-green-500' : 'bg-red-500'}`}></span>
                      <span className="text-xs text-gray-300">
                        {result.home_team?.split(' ')[0]} vs {result.away_team?.split(' ')[0]}
                      </span>
                    </div>
                    <div className="flex items-center space-x-2">
                      <span className={`px-2 py-0.5 rounded text-xs font-bold text-white ${result.predicted_result === 'V' ? 'bg-green-600' :
                          result.predicted_result === 'N' ? 'bg-yellow-600' : 'bg-red-600'
                        }`}>
                        {result.predicted_result === 'V' ? '1' : result.predicted_result === 'N' ? 'X' : '2'}
                      </span>
                      <span className={`text-xs font-bold ${result.profit_loss >= 0 ? 'text-green-400' : 'text-red-400'
                        }`}>
                        {result.profit_loss >= 0 ? '+' : ''}{result.profit_loss} Ar
                      </span>
                    </div>
                  </div>
                ))
              ) : (
                <div className="text-center py-4 text-gray-500">
                  {currentMatchday ? `Aucune prédiction pour J${currentMatchday}` : 'Sélectionnez une journée'}
                </div>
              )}

              {/* Daily sum block */}
              {getCurrentMatchdayResults().length > 0 && (
                <div className="mt-3 p-3 bg-gray-800 rounded flex justify-between items-center border border-gray-700/50">
                  <span className="text-sm font-bold text-gray-300">Total J{currentMatchday}</span>
                  <span className={`text-base font-black ${getCurrentMatchdayResults().reduce((a: number, b: any) => a + (b.profit_loss || 0), 0) >= 0
                      ? 'text-green-500'
                      : 'text-red-500'
                    }`}>
                    {getCurrentMatchdayResults().reduce((a: number, b: any) => a + (b.profit_loss || 0), 0) >= 0 ? '+' : ''}
                    {getCurrentMatchdayResults().reduce((a: number, b: any) => a + (b.profit_loss || 0), 0)} Ar
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Statistiques globales */}
        {top2Data?.historical_performance && (
          <div className="mt-4 pt-4 border-t border-gray-700">
            <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
              <div className="text-center">
                <div className="text-2xl font-bold text-purple-400">
                  {top2Data.historical_performance.total_predictions}
                </div>
                <div className="text-xs text-gray-400">Prédictions Totales</div>
              </div>
              <div className="text-center">
                <div className="text-2xl font-bold text-green-400">
                  {((top2Data.historical_performance.accuracy || 0) * 100).toFixed(0)}%
                </div>
                <div className="text-xs text-gray-400">Précision</div>
              </div>
              <div className="text-center">
                <div className="text-2xl font-bold text-blue-400">
                  {top2Data.historical_performance.total_predictions * 1000} Ar
                </div>
                <div className="text-xs text-gray-400">Total Mises</div>
              </div>
              <div className="text-center">
                <div className={`text-2xl font-bold ${top2Data.historical_performance.profit_loss >= 0 ? 'text-green-400' : 'text-red-400'
                  }`}>
                  {top2Data.historical_performance.profit_loss >= 0 ? '+' : ''}{top2Data.historical_performance.profit_loss?.toFixed(0)} Ar
                </div>
                <div className="text-xs text-gray-400">Profit/Perte</div>
              </div>
              <div className="text-center">
                <div className={`text-2xl font-bold ${top2Data.historical_performance.roi >= 0 ? 'text-green-400' : 'text-red-400'
                  }`}>
                  {((top2Data.historical_performance.roi || 0) * 100).toFixed(1)}%
                </div>
                <div className="text-xs text-gray-400">ROI</div>
              </div>
            </div>
          </div>
        )}
        </div>
      )}
    </div>
  )
}
