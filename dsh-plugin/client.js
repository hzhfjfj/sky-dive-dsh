/**
 * Browser half of the Voice Ring DSH bundle.
 *
 * 1. Registers the active ordinary conversation session (composer dock).
 * 2. Shows a compact live status strip in the composer dock: backend
 *    connection, microphone listening, last voice command, DSH busy/idle and
 *    the active TTS provider.
 * 3. Polls the local Voice Ring bridge and sends new voice commands into that
 *    session with conversation.send(). If the session is already running, the
 *    in-flight turn is cancelled first, so a new voice command is an actual
 *    interruption rather than a queued turn.
 * 4. After voice has been used in a session, sends each newly completed DSH
 *    final assistant answer back to the bridge for TTS playback. Responses
 *    belonging to a turn cancelled by a voice interruption are not read aloud.
 */
window.__ModuleLoader__.load({
  id: 'sky-dive-dsh',
  factory(require) {
    const React = require('react')
    const h = React.createElement
    const ENDPOINT = 'http://127.0.0.1:8765'
    const POLL_MS = 400
    const STATUS_POLL_MS = 800

    let ctxRef = null
    let timer = null
    let polling = false
    let stopped = true
    let firstPoll = true
    let since = 0
    let orderCounter = 0
    let statusTimer = null
    let statusPolling = false

    /** Snapshot rendered by the composer status strip. */
    let bridgeStatus = {
      statusChecked: false,
      bridgeOnline: false,
      bridgeError: '',
      listening: false,
      bridgeVersion: '',
      queued: 0,
      pendingPolls: 0,
      lastPendingAt: 0,
      clientEvents: 0,
      lastClientEvent: null,
      ttsProvider: '',
      ttsEnabled: false,
      ttsVoice: '',
      ttsLast: '',
      ttsError: '',
      engineAck: '',
      engineReply: '',
      engineSpeech: '',
      lastVoice: '',
      lastVoiceAt: 0,
      lastRecognition: null,
      lastRecognitionAt: 0,
      lastRecognitionKey: '',
      inputDevice: '',
      inputBlocks: 0,
      inputBlockMs: null,
      inputRestarts: 0,
      inputAgeMs: null,
      liveWelcome: null,
      lastLiveWelcome: '',
      lastLiveWelcomeAt: 0,
      lastInjected: '',
      lastInjectedAt: 0,
      lastReplyShared: '',
      lastReplySharedAt: 0,
      lastError: '',
      lastErrorAt: 0,
      lastStatusAt: 0,
      cerebellum: null,
      warmup: null,
    }
    const statusListeners = new Set()

    function updateStatus(patch) {
      bridgeStatus = { ...bridgeStatus, ...patch }
      for (const listener of statusListeners) {
        try {
          listener()
        } catch (error) {
          console.warn('[voice-ring] status listener failed', error)
        }
      }
    }

    /** Ordinary session docks currently mounted; last mounted wins. */
    const mounted = []
    /** Sessions in which the user has used voice at least once this page load. */
    const voiceSessions = new Set()
    /** Turn-tail final nodes already handled (speak once). */
    const seenTurnTails = new Set()
    /** Chat snapshots whose existing history has been baselined. */
    const baselinedChats = new Set()
    /** Current running state of each ordinary session. */
    const runningSessions = new Map()
    /** Highest turn number seen for each session, including an open running turn. */
    const latestTurns = new Map()
    /** Turn numbers at or below this value were interrupted and must not speak. */
    const suppressedThroughTurn = new Map()

    function currentSessionId() {
      return mounted.length > 0 ? mounted[mounted.length - 1].sessionId : null
    }

    function conversationFor(sessionId) {
      try {
        const scope = ctxRef?.sessions?.scope?.(sessionId)
        const conversation = scope?.get ? scope.get('conversation') : null
        return conversation && typeof conversation.send === 'function'
          ? conversation
          : null
      } catch (error) {
        console.warn('[voice-ring] cannot resolve conversation scope', error)
        return null
      }
    }

    function schedule() {
      if (stopped) return
      timer = setTimeout(poll, POLL_MS)
    }

    async function poll() {
      if (stopped) return
      if (polling) {
        schedule()
        return
      }
      polling = true
      const controller = new AbortController()
      const abortTimer = setTimeout(() => controller.abort(), 2500)
      try {
        const sessionId = currentSessionId()

        const response = await fetch(`${ENDPOINT}/pending?since=${since}`, {
          cache: 'no-store',
          signal: controller.signal,
        })
        if (!response.ok) return
        const data = await response.json()
        const last = Number(data.last || 0)

        // The bridge keeps a queue; its first successful poll aligns the
        // cursor and ignores old commands. A lower last value means the Voice
        // Ring process restarted and ids restarted from 0.
        if (firstPoll || last < since) {
          firstPoll = false
          since = last
          return
        }

        const lines = Array.isArray(data.lines) ? data.lines : []
        const fresh = lines.filter((item) => Number(item.i || 0) > since)
        if (fresh.length > 0) {
          const latest = fresh[fresh.length - 1]
          updateStatus({
            lastVoice: String(latest.text || '').trim(),
            lastVoiceAt: Number(latest.ts || Date.now()),
          })
        }

        // With no open conversation, consume new commands instead of sending
        // stale microphone input into whatever session opens later.
        if (!sessionId) {
          if (fresh.length > 0) {
            updateStatus({
              lastError: '收到语音，但当前没有打开普通会话',
              lastErrorAt: Date.now(),
            })
          }
          since = last
          return
        }

        for (const item of lines) {
          if (stopped) break
          const index = Number(item.i || 0)
          if (index <= since) continue
          const text = String(item.text || '').trim()
          if (!text) {
            since = index
            continue
          }
          const conversation = conversationFor(sessionId)
          if (conversation === null) {
            updateStatus({
              lastError: '当前会话无法取得 conversation，未能发送语音',
              lastErrorAt: Date.now(),
            })
            break
          }

          // A voice command is an interruption: any final from a turn that
          // existed before this command must not be read aloud. Mark it even
          // when the session no longer looks busy: the previous turn's final
          // can still become visible for a short moment after it completed.
          const interruptedTurn = latestTurns.get(sessionId) ?? 0
          suppressedThroughTurn.set(
            sessionId,
            Math.max(suppressedThroughTurn.get(sessionId) ?? 0, interruptedTurn),
          )
          if (runningSessions.get(sessionId) === true) {
            try {
              await conversation.cancel()
              report('interrupted', { sessionId, turn: interruptedTurn })
            } catch (error) {
              console.error('[voice-ring] conversation.cancel failed', error)
              updateStatus({
                lastError: `取消当前回合失败：${String(error?.message || error)}`,
                lastErrorAt: Date.now(),
              })
              report('interrupt-error', {
                sessionId,
                message: String(error?.message || error),
              })
            }
          }

          try {
            await conversation.send(text)
            since = index
            voiceSessions.add(sessionId)
            updateStatus({
              lastInjected: text,
              lastInjectedAt: Date.now(),
              lastError: '',
              lastErrorAt: 0,
            })
            console.log('[voice-ring] sent to DSH:', text)
            report('injected', { sessionId, chars: text.length })
          } catch (error) {
            console.error('[voice-ring] conversation.send failed', error)
            updateStatus({
              lastError: `发送到会话失败：${String(error?.message || error)}`,
              lastErrorAt: Date.now(),
            })
            report('inject-error', { sessionId, message: String(error?.message || error) })
            break
          }
        }
      } catch (error) {
        if (error?.name !== 'AbortError') {
          // Bridge not started yet or page temporarily offline: quiet retry.
        }
      } finally {
        clearTimeout(abortTimer)
        polling = false
        schedule()
      }
    }

    function scheduleStatus() {
      if (stopped) return
      statusTimer = setTimeout(pollStatus, STATUS_POLL_MS)
    }

    async function pollStatus() {
      statusTimer = null
      if (stopped) return
      if (statusPolling) {
        scheduleStatus()
        return
      }
      statusPolling = true
      const controller = new AbortController()
      const abortTimer = setTimeout(() => controller.abort(), 2000)
      try {
        const response = await fetch(`${ENDPOINT}/status`, {
          cache: 'no-store',
          signal: controller.signal,
        })
        if (!response.ok) throw new Error(`HTTP ${response.status}`)
        const data = await response.json()
        if (stopped) return
        const tts = data.tts && typeof data.tts === 'object' ? data.tts : {}
        const edge = tts.edge && typeof tts.edge === 'object' ? tts.edge : {}
        const sapi = tts.sapi && typeof tts.sapi === 'object' ? tts.sapi : {}
        const provider = String(tts.provider || '')
        const recognition =
          data.last_recognition && typeof data.last_recognition === 'object'
            ? data.last_recognition
            : null
        const recognitionKey = recognition
          ? `${recognition.raw || ''}|${recognition.stage || ''}|${recognition.valid ? '1' : '0'}`
          : ''
        updateStatus({
          statusChecked: true,
          bridgeOnline: true,
          bridgeError: '',
          listening: data.listening === true,
          bridgeVersion: String(data.version || ''),
          queued: Number(data.queued || 0),
          pendingPolls: Number(data.pending_polls || 0),
          lastPendingAt: Number(data.last_pending_at || 0),
          clientEvents: Number(data.client_events || 0),
          lastClientEvent: data.last_client_event || null,
          ttsProvider: provider,
          ttsEnabled: Boolean(tts.enabled),
          ttsVoice: String(tts.voice || ''),
          ttsLast: String(edge.last_spoken || sapi.last_spoken || ''),
          ttsError: String(
            (provider === 'sapi' ? sapi.last_error : edge.last_error) || '',
          ),
          engineAck: String(data.last_dsh_ack || ''),
          engineReply: String(data.last_dsh_reply || ''),
          engineSpeech: String(data.last_dsh_speech || ''),
          lastRecognition: recognition,
          lastRecognitionKey: recognitionKey,
          lastRecognitionAt:
            recognitionKey !== bridgeStatus.lastRecognitionKey
              ? Date.now()
              : bridgeStatus.lastRecognitionAt,
          inputDevice: String(data.input_device || ''),
          inputBlocks: Number(data.input_blocks || 0),
          inputBlockMs:
            data.input_block_ms === null ||
            data.input_block_ms === undefined
              ? null
              : Number(data.input_block_ms),
          inputRestarts: Number(data.input_restarts || 0),
          inputAgeMs:
            data.last_input_age_ms === null ||
            data.last_input_age_ms === undefined
              ? null
              : Number(data.last_input_age_ms),
          liveWelcome:
            data.live_welcome && typeof data.live_welcome === 'object'
              ? data.live_welcome
              : null,
          lastLiveWelcome: String(data.last_live_welcome || ''),
          lastLiveWelcomeAt: Number(data.last_live_welcome_at || 0),
          cerebellum:
            data.cerebellum && typeof data.cerebellum === 'object'
              ? data.cerebellum
              : null,
          warmup:
            data.warmup && typeof data.warmup === 'object' ? data.warmup : null,
          lastStatusAt: Date.now(),
        })
      } catch (error) {
        if (stopped) return
        updateStatus({
          statusChecked: true,
          bridgeOnline: false,
          listening: false,
          bridgeError:
            error?.name === 'AbortError'
              ? '状态请求超时'
              : String(error?.message || error),
          lastStatusAt: Date.now(),
        })
      } finally {
        clearTimeout(abortTimer)
        statusPolling = false
        scheduleStatus()
      }
    }

    function startPoller() {
      if (!stopped) return
      stopped = false
      firstPoll = true
      since = 0
      schedule()
      void pollStatus()
    }

    function stopPoller() {
      stopped = true
      if (timer !== null) {
        clearTimeout(timer)
        timer = null
      }
      if (statusTimer !== null) {
        clearTimeout(statusTimer)
        statusTimer = null
      }
    }

    function assistantTextFromTurnTail(node) {
      const finalNode = node?.data?.closing?.finalNode
      if (finalNode === undefined || finalNode === null) return ''
      const blocks = Array.isArray(finalNode.blocks) ? finalNode.blocks : []
      return blocks
        .filter((block) => block && block.kind === 'text' && typeof block.text === 'string')
        .map((block) => block.text)
        .join('\n')
        .trim()
    }

    async function postReply(text) {
      try {
        const response = await fetch(`${ENDPOINT}/reply`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text }),
        })
        if (response.ok) {
          updateStatus({
            lastReplyShared: text,
            lastReplySharedAt: Date.now(),
          })
        }
      } catch {
        // Diagnostics/readback failures must never break DSH.
      }
    }

    async function setWarmupEnabled(enabled) {
      const response = await fetch(`${ENDPOINT}/warmup`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: Boolean(enabled) }),
      })
      let payload = {}
      try {
        payload = await response.json()
      } catch {
        payload = {}
      }
      if (!response.ok || payload?.ok === false) {
        throw new Error(payload?.error || `HTTP ${response.status}`)
      }
      return payload
    }

    /**
     * Local diagnostics only: no voice text leaves the machine. The bridge may
     * be an older build without this endpoint, so failures are ignored.
     */
    function report(kind, detail) {
      try {
        fetch(`${ENDPOINT}/client-event`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ kind, detail }),
        }).catch(() => {})
      } catch {
        // Diagnostics must never break voice handling.
      }
    }

    function shortText(text, maxLength = 64) {
      const value = String(text || '').replace(/\s+/g, ' ').trim()
      if (value.length <= maxLength) return value
      return `${value.slice(0, Math.max(0, maxLength - 1))}…`
    }

    function agoText(timestamp) {
      const value = Number(timestamp || 0)
      if (!value) return ''
      const seconds = Math.max(0, Math.floor((Date.now() - value) / 1000))
      if (seconds < 3) return '刚刚'
      if (seconds < 60) return `${seconds} 秒前`
      const minutes = Math.floor(seconds / 60)
      if (minutes < 60) return `${minutes} 分钟前`
      return new Date(value).toLocaleTimeString()
    }

    function ttsProviderLabel(provider) {
      if (provider === 'edge') return 'Edge'
      if (provider === 'local') return '本地 VITS'
      if (provider === 'sapi') return 'SAPI'
      return provider || 'TTS'
    }

    function recognitionStageLabel(stage) {
      if (stage === 'candidate') return '有效'
      if (stage === 'no_wake') return '未找到“小D”'
      if (stage === 'incomplete') return '内容不完整'
      if (stage === 'garbage') return '噪声/复读'
      if (stage === 'time') return '超过 3 秒'
      return stage || '未知'
    }

    const STATUS_COLORS = {
      text: 'var(--dsw-alias-label-primary, var(--dsw-alias-text-primary, currentColor))',
      muted:
        'var(--dsw-alias-label-secondary, var(--dsw-alias-text-secondary, rgba(127, 127, 127, 0.95)))',
      border: 'var(--dsw-alias-border-primary, rgba(127, 127, 127, 0.28))',
      panel:
        'var(--dsw-alias-bg-layer-1, var(--dsw-alias-bg-secondary, #ffffff))',
      ok: 'var(--dsw-alias-status-success, #16a34a)',
      warn: 'var(--dsw-alias-status-warning, #d97706)',
      bad: 'var(--dsw-alias-status-danger, #dc2626)',
    }

    const STATUS_STYLES = {
      root: {
        position: 'fixed',
        top: '88px',
        right: '16px',
        zIndex: 60,
        width: '320px',
        maxWidth: 'calc(100vw - 32px)',
        maxHeight: 'calc(100vh - 120px)',
        overflowY: 'auto',
        boxSizing: 'border-box',
        padding: '10px 12px',
        margin: 0,
        border: `1px solid ${STATUS_COLORS.border}`,
        borderRadius: '12px',
        background: STATUS_COLORS.panel,
        color: STATUS_COLORS.text,
        boxShadow: '0 10px 30px rgba(0, 0, 0, 0.18)',
        fontSize: '12px',
        lineHeight: '1.45',
        userSelect: 'text',
        pointerEvents: 'auto',
      },
      row: {
        display: 'flex',
        flexWrap: 'wrap',
        alignItems: 'center',
        gap: '6px 9px',
        cursor: 'grab',
        touchAction: 'none',
        userSelect: 'none',
      },
      dragHandle: {
        color: STATUS_COLORS.muted,
        fontSize: '12px',
        lineHeight: 1,
        letterSpacing: '-2px',
        cursor: 'grab',
      },
      dot: (tone) => ({
        width: '8px',
        height: '8px',
        flex: '0 0 8px',
        borderRadius: '50%',
        background: STATUS_COLORS[tone] || STATUS_COLORS.muted,
        boxShadow: `0 0 0 2px ${STATUS_COLORS.border}`,
      }),
      brand: {
        fontWeight: 600,
        whiteSpace: 'nowrap',
      },
      badge: {
        color: STATUS_COLORS.muted,
        whiteSpace: 'nowrap',
      },
      voice: {
        flex: '1 1 220px',
        minWidth: 0,
        overflow: 'hidden',
        textOverflow: 'ellipsis',
        whiteSpace: 'nowrap',
        color: STATUS_COLORS.muted,
      },
      liveRow: {
        display: 'flex',
        flexWrap: 'wrap',
        gap: '4px 9px',
        marginTop: '6px',
        paddingTop: '6px',
        borderTop: `1px solid ${STATUS_COLORS.border}`,
        color: STATUS_COLORS.muted,
        fontSize: '11px',
      },
      details: {
        marginTop: '3px',
      },
      summary: {
        cursor: 'pointer',
        color: STATUS_COLORS.muted,
        fontSize: '11px',
        userSelect: 'none',
      },
      panel: {
        display: 'grid',
        gap: '3px',
        marginTop: '5px',
        paddingTop: '5px',
        borderTop: `1px solid ${STATUS_COLORS.border}`,
      },
      detailRow: {
        display: 'flex',
        gap: '8px',
        alignItems: 'flex-start',
      },
      detailKey: {
        flex: '0 0 82px',
        color: STATUS_COLORS.muted,
      },
      detailValue: {
        flex: '1 1 auto',
        minWidth: 0,
        overflowWrap: 'anywhere',
      },
      error: {
        color: STATUS_COLORS.bad,
      },
    }

    const STATUS_POSITION_KEY = 'sky-dive-dsh-status-position-v1'

    function loadStatusPosition() {
      if (typeof window === 'undefined') return null
      try {
        const raw = window.localStorage.getItem(STATUS_POSITION_KEY)
        if (!raw) return null
        const parsed = JSON.parse(raw)
        if (
          !parsed ||
          !Number.isFinite(Number(parsed.left)) ||
          !Number.isFinite(Number(parsed.top))
        ) {
          return null
        }
        return { left: Number(parsed.left), top: Number(parsed.top) }
      } catch {
        return null
      }
    }

    function saveStatusPosition(position) {
      if (typeof window === 'undefined' || !position) return
      try {
        window.localStorage.setItem(
          STATUS_POSITION_KEY,
          JSON.stringify({
            left: Math.round(position.left),
            top: Math.round(position.top),
          }),
        )
      } catch {
        // Local storage can be disabled; dragging still works for this session.
      }
    }

    function clampStatusPosition(position, element) {
      const margin = 8
      const rect = element ? element.getBoundingClientRect() : null
      const width = rect && rect.width > 0 ? rect.width : 320
      const height = rect && rect.height > 0 ? rect.height : 200
      const maxLeft = Math.max(margin, window.innerWidth - width - margin)
      const maxTop = Math.max(
        margin,
        window.innerHeight - Math.min(height, window.innerHeight - margin * 2) - margin,
      )
      return {
        left: Math.min(Math.max(Number(position.left) || 0, margin), maxLeft),
        top: Math.min(Math.max(Number(position.top) || 0, margin), maxTop),
      }
    }

    function detailRow(label, value, tone) {
      return h(
        'div',
        { style: STATUS_STYLES.detailRow },
        h('span', { style: STATUS_STYLES.detailKey }, label),
        h(
          'span',
          {
            style:
              tone === 'bad'
                ? { ...STATUS_STYLES.detailValue, ...STATUS_STYLES.error }
                : STATUS_STYLES.detailValue,
          },
          value || '无',
        ),
      )
    }

    function VoiceRingDock(props) {
      const sessionId = props.sessionId
      const useSession = props.useSession
      const useConversation = props.useConversation
      const subagent = useSession((snapshot) => snapshot?.subagent ?? null)
      const running = useSession((snapshot) => snapshot?.running === true)
      const chat = useConversation((snapshot) => snapshot.views.get('chat') ?? null)
      React.useEffect(() => {
        if (!sessionId || subagent) return undefined
        runningSessions.set(sessionId, running)
        return () => {
          if (runningSessions.get(sessionId) === running) {
            runningSessions.delete(sessionId)
          }
        }
      }, [sessionId, subagent, running])

      React.useEffect(() => {
        if (!sessionId || subagent) return undefined
        orderCounter += 1
        const entry = { sessionId, order: orderCounter }
        mounted.push(entry)
        let hasSessions = false
        try {
          hasSessions = Boolean(ctxRef?.sessions)
        } catch {
          hasSessions = false
        }
        // Diagnostics: proves whether the Client slot mounted and whether the
        // Cordis session service is actually reachable for this session.
        report('session-registered', {
          sessionId,
          hasSessions,
          canInject: conversationFor(sessionId) !== null,
        })
        return () => {
          const index = mounted.indexOf(entry)
          if (index >= 0) mounted.splice(index, 1)
        }
      }, [sessionId, subagent])

      React.useEffect(() => {
        if (!sessionId || subagent || !chat) return undefined
        let latestTurn = 0
        for (const turn of chat.timeline.turns.values()) {
          if (Number.isFinite(turn.turn) && turn.turn > latestTurn) latestTurn = turn.turn
        }
        latestTurns.set(sessionId, latestTurn)

        const nodes = chat.nodes.values()
        const turnTails = []
        for (const node of nodes) {
          if (node.kind !== 'turn-tail') continue
          const turn = Number(node?.data?.turn ?? 0)
          const finalNode = node?.data?.closing?.finalNode
          const fallbackKey = `${turn}:${finalNode?.seq ?? 0}`
          turnTails.push({
            node,
            finalNode,
            turn,
            key: `${sessionId}:${node.key ?? fallbackKey}`,
          })
        }

        // The first snapshot for a session is history: remember it so enabling
        // the plugin does not replay old answers through TTS.
        if (!baselinedChats.has(sessionId)) {
          baselinedChats.add(sessionId)
          for (const item of turnTails) seenTurnTails.add(item.key)
          return undefined
        }

        if (!voiceSessions.has(sessionId)) return undefined
        const suppressedThrough = suppressedThroughTurn.get(sessionId) ?? 0
        for (const item of turnTails) {
          if (seenTurnTails.has(item.key)) continue
          seenTurnTails.add(item.key)
          if (item.turn > 0 && item.turn <= suppressedThrough) continue
          if (!item.finalNode) continue
          const text = assistantTextFromTurnTail(item.node)
          if (text) {
            console.log('[voice-ring] sending DSH final reply to TTS')
            postReply(text)
          }
        }
        return undefined
      }, [chat, sessionId, subagent])

      return null
    }

    function VoiceRingStatusOverlay() {
      const [, setStatusVersion] = React.useState(0)
      const [position, setPosition] = React.useState(() => loadStatusPosition())
      const [warmupPending, setWarmupPending] = React.useState(false)
      const [warmupError, setWarmupError] = React.useState('')
      const rootRef = React.useRef(null)
      const dragRef = React.useRef(null)

      React.useEffect(() => {
        const listener = () => setStatusVersion((version) => version + 1)
        statusListeners.add(listener)
        return () => {
          statusListeners.delete(listener)
        }
      }, [])

      React.useEffect(() => {
        setPosition((current) => {
          if (!current) return current
          const clamped = clampStatusPosition(current, rootRef.current)
          return clamped.left === current.left && clamped.top === current.top
            ? current
            : clamped
        })
      }, [])

      React.useEffect(() => {
        const onResize = () => {
          setPosition((current) =>
            current ? clampStatusPosition(current, rootRef.current) : current,
          )
        }
        window.addEventListener('resize', onResize)
        return () => window.removeEventListener('resize', onResize)
      }, [])

      const startDrag = (event) => {
        if (event.button !== 0) return
        const element = rootRef.current
        if (!element) return
        const rect = element.getBoundingClientRect()
        dragRef.current = {
          pointerId: event.pointerId,
          startX: event.clientX,
          startY: event.clientY,
          left: rect.left,
          top: rect.top,
        }
        try {
          event.currentTarget.setPointerCapture(event.pointerId)
        } catch {
          // Pointer capture is best-effort (synthetic events may not have it).
        }
        event.preventDefault()
      }

      const moveDrag = (event) => {
        const drag = dragRef.current
        if (!drag || drag.pointerId !== event.pointerId) return
        const element = rootRef.current
        if (!element) return
        setPosition(
          clampStatusPosition(
            {
              left: drag.left + event.clientX - drag.startX,
              top: drag.top + event.clientY - drag.startY,
            },
            element,
          ),
        )
      }

      const endDrag = (event) => {
        const drag = dragRef.current
        if (!drag) return
        dragRef.current = null
        try {
          if (event.currentTarget.hasPointerCapture(drag.pointerId)) {
            event.currentTarget.releasePointerCapture(drag.pointerId)
          }
        } catch {
          // The capture may already be gone.
        }
        setPosition((current) => {
          saveStatusPosition(current)
          return current
        })
      }

      const sessionId = currentSessionId()
      const subagent = false
      const running = sessionId ? Boolean(runningSessions.get(sessionId)) : false
      const s = bridgeStatus
      const ttsName = ttsProviderLabel(s.ttsProvider)
      const readyConversation =
        Boolean(sessionId) &&
        !subagent &&
        conversationFor(sessionId) !== null
      const sessionLabel = subagent
        ? '子代理不注入'
        : !sessionId
          ? '没有打开会话'
          : readyConversation
            ? '会话已就绪'
            : '会话不可注入'
      const bridgeLabel = !s.statusChecked
        ? '连接检查中'
        : s.bridgeOnline
          ? s.listening
            ? '监听中'
            : '已连接，未监听'
          : '后台未连接'
      const inputStalled =
        s.bridgeOnline &&
        s.listening &&
        (s.inputAgeMs === null ||
          s.inputAgeMs > 3000 ||
          (s.inputRestarts > 0 && !s.inputBlocks))
      const dotTone = !s.statusChecked
        ? 'warn'
        : !s.bridgeOnline
          ? 'bad'
          : s.listening && readyConversation && !inputStalled
            ? 'ok'
            : 'warn'
      const dshLabel = running ? 'DSH 回答中' : 'DSH 空闲'
      const ttsLabel = !s.statusChecked
        ? 'TTS 检查中'
        : s.ttsEnabled
          ? `TTS ${ttsName}`
          : 'TTS 关闭'
      const recognition = s.lastRecognition
      const recognitionText =
        recognition && (recognition.raw || recognition.normalized)
          ? `最近听到：${shortText(
              recognition.raw || recognition.normalized,
              28,
            )}（${recognitionStageLabel(recognition.stage)}）`
          : ''
      const lastVoiceText =
        recognitionText && s.lastRecognitionAt >= s.lastVoiceAt
          ? recognitionText
          : s.lastVoice
            ? `最近语音：${shortText(s.lastVoice, 34)}`
            : recognitionText || '等待“小D + 指令”'
      const bridgeDetail = !s.statusChecked
        ? '检查中'
        : s.bridgeOnline
          ? `在线${s.bridgeVersion ? ` · v${s.bridgeVersion}` : ''}${s.queued ? ` · 待处理 ${s.queued}` : ''}`
          : s.bridgeError || '未连接'
      const listeningDetail = !s.statusChecked
        ? '检查中'
        : s.bridgeOnline
          ? s.listening
            ? '是'
            : '否'
          : '未知'
      const ttsDetail = `${ttsName}${s.ttsEnabled ? '' : '（已关闭）'}${
        s.ttsVoice ? ` · ${s.ttsVoice}` : ''
      }`
      const ttsDetailLabel = !s.statusChecked ? '检查中' : ttsDetail
      const warmup = s.warmup
      const warmupOn = Boolean(warmup && warmup.enabled !== false)
      const warmupLabel = !warmup
        ? '未接入'
        : warmup.enabled === false
          ? '已关闭'
          : !warmup.running
            ? '未运行'
            : warmup.busy
              ? '暖场播报中'
              : warmup.generating
                ? '生成暖场中'
                : '暖场待命'
      const warmupDetail = !warmup
        ? '未接入'
        : warmup.enabled === false
          ? `暖场已关闭${warmup.last_error ? ` · 错误：${warmup.last_error}` : ''}`
          : `${warmupLabel} · 静默 ${Math.round(
              Number(warmup.silence_s || 0),
            )}/${Math.round(Number(warmup.trigger_seconds || 5))} 秒${
              warmup.awaiting_answer ? ' · 等待你的回答' : ''
            }${warmup.last_text ? ` · 最近：${shortText(warmup.last_text, 80)}` : ''}${
              warmup.last_error ? ` · 错误：${warmup.last_error}` : ''
            }`
      const pollDetail = `客户端事件 ${s.clientEvents} · 轮询 ${s.pendingPolls} 次${
        s.lastStatusAt ? ` · 更新 ${agoText(s.lastStatusAt)}` : ''
      }`
      const inputDetail =
        (s.inputAgeMs === null
          ? `未收到音频帧${s.inputDevice ? ` · ${s.inputDevice}` : ''}`
          : `收到 ${s.inputBlocks} 帧 · 最近 ${Math.max(
              0,
              Math.round(s.inputAgeMs / 1000),
            )} 秒前${s.inputDevice ? ` · ${s.inputDevice}` : ''}`) +
        (s.inputBlockMs
          ? ` · 每块 ${
              s.inputBlockMs >= 1000
                ? `${Number((s.inputBlockMs / 1000).toFixed(1))} 秒`
                : `${s.inputBlockMs}ms`
            }`
          : '') +
        (s.inputRestarts ? ` · 自动重连 ${s.inputRestarts} 次` : '')
      const live = s.liveWelcome
      const liveRunning = Boolean(live && live.running)
      const liveWindowFound = Boolean(live && live.window_found)
      const liveError = live ? String(live.error || '') : ''
      const liveLastEntry = live ? String(live.last_entry || '') : ''
      const liveName = live ? String(live.last_name || '') : ''
      const liveStateLabel = !live
        ? '未接入'
        : liveError
          ? liveError
          : liveRunning
            ? liveWindowFound
              ? '监测中'
              : '等待直播伴侣'
            : '未运行'
      const liveCooldown =
        live && Number(live.cooldown_remaining_s || 0) > 0
          ? `冷却 ${Math.ceil(Number(live.cooldown_remaining_s))} 秒`
          : ''
      const liveDetail = !live
        ? '未接入'
        : liveError
          ? liveError
          : liveRunning
            ? `${
                liveWindowFound ? '监测中' : '等待直播伴侣窗口'
              } · 当前观众：${shortText(liveName, 40) || '无'} · 已检测 ${
                live.detected_count || 0
              } 次 · 满足欢迎条件 ${live.welcome_count || 0} 次${
                liveCooldown ? ` · ${liveCooldown}` : ''
              }`
            : '未运行'
      const errorText =
        s.lastError ||
        s.bridgeError ||
        (s.ttsEnabled && s.ttsError ? s.ttsError : '')

      const toggleWarmup = async (event) => {
        event.preventDefault()
        event.stopPropagation()
        if (!warmup || warmupPending) return
        setWarmupPending(true)
        setWarmupError('')
        try {
          const result = await setWarmupEnabled(!warmupOn)
          updateStatus({
            warmup:
              result && typeof result.warmup === 'object'
                ? result.warmup
                : { ...(warmup || {}), enabled: Boolean(result?.enabled) },
          })
        } catch (error) {
          setWarmupError(String(error?.message || error))
        } finally {
          setWarmupPending(false)
        }
      }

      const rootStyle = position
        ? {
            ...STATUS_STYLES.root,
            left: `${position.left}px`,
            top: `${position.top}px`,
            right: 'auto',
          }
        : STATUS_STYLES.root

      return h(
        'div',
        {
          ref: rootRef,
          style: rootStyle,
          'data-voice-ring-status': 'true',
        },
        h(
          'div',
          {
            style: STATUS_STYLES.row,
            title: '拖动浮窗调整位置',
            onPointerDown: startDrag,
            onPointerMove: moveDrag,
            onPointerUp: endDrag,
            onPointerCancel: endDrag,
            onLostPointerCapture: endDrag,
          },
          h('span', { style: STATUS_STYLES.dragHandle, 'aria-hidden': true }, '⋮⋮'),
          h('span', { style: STATUS_STYLES.dot(dotTone), title: bridgeLabel }),
          h('strong', { style: STATUS_STYLES.brand }, 'sky-dive-dsh'),
          h('span', { style: STATUS_STYLES.badge }, bridgeLabel),
          h('span', { style: STATUS_STYLES.badge }, sessionLabel),
          inputStalled
            ? h('span', { style: STATUS_STYLES.badge }, '麦克风无数据')
            : null,
          h(
            'span',
            {
              style: STATUS_STYLES.voice,
              title: s.lastVoice || '等待说“小D + 指令”',
            },
            lastVoiceText,
          ),
          h('span', { style: STATUS_STYLES.badge }, dshLabel),
          h('span', { style: STATUS_STYLES.badge }, ttsLabel),
          warmup && warmup.enabled !== false && warmup.running
            ? h(
                'span',
                { style: STATUS_STYLES.badge },
                warmup.awaiting_answer
                  ? '暖场等答'
                  : warmup.busy
                    ? '暖场提问'
                    : warmup.generating
                      ? '暖场生成'
                      : '暖场待命',
              )
            : null,
          s.cerebellum && s.cerebellum.enabled
            ? h(
                'span',
                { style: STATUS_STYLES.badge },
                s.cerebellum.ready ? '小脑就绪' : '小脑预热',
              )
            : null,
        ),
        warmup
          ? h(
              'div',
              {
                style: {
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  padding: '6px 10px',
                  borderTop: `1px solid ${STATUS_COLORS.border}`,
                  color: STATUS_COLORS.text,
                  fontSize: 12,
                },
              },
              h('span', { style: { fontWeight: 600 } }, '暖场'),
              h(
                'button',
                {
                  type: 'button',
                  role: 'switch',
                  'aria-checked': warmupOn,
                  'aria-label': '暖场开关',
                  title: warmupOn
                    ? '暖场已开启，点击关闭'
                    : '暖场已关闭，点击开启',
                  disabled: warmupPending,
                  onClick: toggleWarmup,
                  style: {
                    position: 'relative',
                    boxSizing: 'border-box',
                    width: 38,
                    height: 20,
                    borderRadius: 999,
                    border: `1px solid ${STATUS_COLORS.border}`,
                    background: warmupOn
                      ? STATUS_COLORS.ok
                      : 'rgba(127, 127, 127, 0.25)',
                    padding: 0,
                    cursor: warmupPending ? 'wait' : 'pointer',
                    opacity: warmupPending ? 0.6 : 1,
                    transition: 'background 120ms ease',
                  },
                },
                h('span', {
                  'aria-hidden': true,
                  style: {
                    position: 'absolute',
                    boxSizing: 'border-box',
                    top: 2,
                    left: warmupOn ? 20 : 2,
                    width: 14,
                    height: 14,
                    borderRadius: '50%',
                    background: '#fff',
                    transition: 'left 120ms ease',
                  },
                }),
              ),
              h('span', { style: { fontWeight: 600 } }, warmupOn ? '开' : '关'),
              warmupPending ? h('span', null, '切换中…') : null,
              warmupError
                ? h(
                    'span',
                    { style: { color: STATUS_COLORS.bad } },
                    shortText(warmupError, 60),
                  )
                : null,
            )
          : null,
        live
          ? h(
              'div',
              { style: STATUS_STYLES.liveRow },
              h('span', null, `直播观众：${liveStateLabel}`),
              liveCooldown ? h('span', null, liveCooldown) : null,
            )
          : null,
        h(
          'details',
          { style: STATUS_STYLES.details },
          h('summary', { style: STATUS_STYLES.summary }, '详细状态'),
          h(
            'div',
            { style: STATUS_STYLES.panel },
            detailRow('后台', bridgeDetail, s.bridgeOnline ? undefined : 'bad'),
            detailRow('监听', listeningDetail),
            detailRow(
              '麦克风',
              inputDetail,
              s.inputAgeMs === null ||
                s.inputAgeMs > 3000 ||
                (s.inputRestarts > 0 && !s.inputBlocks)
                ? 'bad'
                : undefined,
            ),
            detailRow(
              '直播观众',
              liveDetail,
              liveError ? 'bad' : undefined,
            ),
            detailRow(
              '最近欢迎',
              s.lastLiveWelcome
                ? `${shortText(s.lastLiveWelcome, 120)}${
                    agoText(s.lastLiveWelcomeAt)
                      ? ` · ${agoText(s.lastLiveWelcomeAt)}`
                      : ''
                  }`
                : '无',
            ),
            detailRow('会话', sessionLabel),
            detailRow(
              '小脑',
              s.cerebellum && s.cerebellum.enabled
                ? `${s.cerebellum.ready ? '就绪' : '预热中'}${
                    s.cerebellum.model ? ` · ${s.cerebellum.model}` : ''
                  }${s.cerebellum.error ? ` · ${s.cerebellum.error}` : ''}`
                : '未启用',
            ),
            detailRow('DSH 回合', running ? '回答中' : '空闲'),
            detailRow(
              '最近识别',
              recognition && (recognition.raw || recognition.normalized)
                ? `${shortText(
                    recognition.raw || recognition.normalized,
                    160,
                  )} · ${recognitionStageLabel(recognition.stage)}${
                    agoText(s.lastRecognitionAt)
                      ? ` · ${agoText(s.lastRecognitionAt)}`
                      : ''
                  }`
                : '无',
            ),
            detailRow(
              '最近语音',
              s.lastVoice
                ? `${shortText(s.lastVoice, 160)}${
                    agoText(s.lastVoiceAt) ? ` · ${agoText(s.lastVoiceAt)}` : ''
                  }`
                : '无',
            ),
            detailRow(
              '最近转发',
              s.lastInjected
                ? `${shortText(s.lastInjected, 160)}${
                    agoText(s.lastInjectedAt) ? ` · ${agoText(s.lastInjectedAt)}` : ''
                  }`
                : '无',
            ),
            detailRow(
              '最近回传',
              s.lastReplyShared
                ? `${shortText(s.lastReplyShared, 160)}${
                    agoText(s.lastReplySharedAt)
                      ? ` · ${agoText(s.lastReplySharedAt)}`
                      : ''
                  }`
                : '无',
            ),
            detailRow('最近确认', s.engineAck ? shortText(s.engineAck, 160) : '无'),
            detailRow(
              '最近播报',
              s.ttsLast || s.engineSpeech
                ? shortText(s.ttsLast || s.engineSpeech, 160)
                : '无',
            ),
            detailRow('TTS', ttsDetailLabel),
            detailRow('暖场', warmupDetail, warmup && warmup.last_error ? 'bad' : undefined),
            detailRow(
              '对话',
              warmup && warmup.dialogue_summary
                ? shortText(warmup.dialogue_summary, 240)
                : '暂无对话记录',
            ),
            detailRow('客户端', pollDetail),
            detailRow('错误', errorText || '无', errorText ? 'bad' : undefined),
          ),
        ),
      )
    }

    return {
      // `sessions` is needed for the conversation.send() path. Without it the
      // Cordis context does not expose the client session service here, and
      // commands are polled but can never be injected into a session.
      inject: ['slots', 'sessions'],
      apply(ctx) {
        ctxRef = ctx
        let hasSessions = false
        try {
          hasSessions = Boolean(ctx.sessions)
        } catch {
          hasSessions = false
        }
        report('loaded', { hasSessions, inject: ['slots', 'sessions'] })
        startPoller()
        ctx.effect(() => () => {
          stopPoller()
          mounted.length = 0
          voiceSessions.clear()
          seenTurnTails.clear()
          baselinedChats.clear()
          runningSessions.clear()
          latestTurns.clear()
          suppressedThroughTurn.clear()
        })
        ctx.slots.inject('conversation.composer.dock', () =>
          ctx.slots.register(
            {
              name: 'conversation.composer.dock',
              id: 'sky-dive-dsh',
              order: 95,
            },
            VoiceRingDock,
          ),
        )
        // Root-level overlay: the composer area sits inside a transformed
        // stack, so a fixed card there would still be anchored to the input.
        ctx.slots.inject('shell.overlay', () =>
          ctx.slots.register(
            {
              name: 'shell.overlay',
              id: 'sky-dive-dsh-status',
              order: 95,
              label: 'sky-dive-dsh',
            },
            VoiceRingStatusOverlay,
          ),
        )
      },
    }
  },
})
