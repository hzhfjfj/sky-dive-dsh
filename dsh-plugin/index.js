/**
 * Host side of the Voice Ring DSH bundle.
 *
 * It owns the Voice Ring backend process: when this bundle is active it starts
 * `python -m voice_ring --dsh-mode` (headless ASR + TTS + local HTTP bridge),
 * and stops it again when the plugin unloads. If a bridge is already running
 * (for example one started manually), it attaches to that bridge instead of
 * spawning a second instance.
 *
 * On startup it also verifies the backend's /status and periodically watches
 * the microphone stream. A wedged audio callback stream can survive the
 * backend's own 5-second stream restart; if that happens repeatedly, this host
 * restarts the whole backend process once so the audio stack is reopened.
 */
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import http from 'node:http'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const BRIDGE_PORT = 8765
const DEFAULT_PROJECT_DIR = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  '..',
)
const DEFAULT_PYTHON =
  process.platform === 'win32' ? '.venv\\Scripts\\python.exe' : '.venv/bin/python'
const DEFAULT_CEREBELLUM_MODEL = 'qwen3.5:4b'
const DEFAULT_CEREBELLUM_HOST = 'http://127.0.0.1:11434'
const PREFIX = '[sky-dive-dsh]'
const HEALTH_INTERVAL_MS = 10_000
const HEALTH_RESTART_COOLDOWN_MS = 180_000
const STARTUP_WAIT_MS = 30_000

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

function bridgeAlive(port, timeoutMs = 800) {
  return new Promise((resolve) => {
    let settled = false
    const finish = (value) => {
      if (settled) return
      settled = true
      resolve(value)
    }
    const request = http.get(
      { host: '127.0.0.1', port, path: '/status', timeout: timeoutMs },
      (response) => {
        response.resume()
        finish(response.statusCode === 200)
      },
    )
    request.on('timeout', () => {
      request.destroy()
      finish(false)
    })
    request.on('error', () => finish(false))
  })
}

function bridgeStatus(port, timeoutMs = 1800) {
  return new Promise((resolve) => {
    let settled = false
    let body = ''
    const finish = (value) => {
      if (settled) return
      settled = true
      resolve(value)
    }
    const request = http.get(
      { host: '127.0.0.1', port, path: '/status', timeout: timeoutMs },
      (response) => {
        if (response.statusCode !== 200) {
          response.resume()
          finish(null)
          return
        }
        response.setEncoding('utf8')
        response.on('data', (chunk) => {
          body += chunk
          if (body.length > 2_000_000) {
            request.destroy()
            finish(null)
          }
        })
        response.on('end', () => {
          try {
            finish(JSON.parse(body))
          } catch {
            finish(null)
          }
        })
        response.on('error', () => finish(null))
      },
    )
    request.on('timeout', () => {
      request.destroy()
      finish(null)
    })
    request.on('error', () => finish(null))
  })
}

export function apply(ctx, config = {}) {
  const projectDir = String(config.projectDir || DEFAULT_PROJECT_DIR)
  const pythonExe = path.isAbsolute(String(config.pythonExe || ''))
    ? String(config.pythonExe)
    : path.join(projectDir, String(config.pythonExe || DEFAULT_PYTHON))
  const dataDir = config.dataDir ? String(config.dataDir) : ''
  const cerebellumModel = String(config.cerebellumModel || DEFAULT_CEREBELLUM_MODEL)
  const cerebellumHost = String(config.cerebellumHost || DEFAULT_CEREBELLUM_HOST)
  const cerebellumEnabled = config.cerebellumEnabled !== false

  let child = null
  let owned = false
  let disposed = false
  let starting = false
  let killTimer = null
  let healthTimer = null
  let healthRecovering = false
  let healthFailureTicks = 0
  let healthStallTicks = 0
  let healthLastBlocks = null
  let healthLastRestarts = null
  let healthRestartAt = 0
  let startupCheckRunning = false

  const log = (...args) => console.log(PREFIX, ...args)

  function stopChild() {
    const current = child
    child = null
    owned = false
    if (killTimer) {
      clearTimeout(killTimer)
      killTimer = null
    }
    if (current === null) return
    try {
      if (current.stdin) current.stdin.end()
    } catch { /* already closed */ }
    killTimer = setTimeout(() => {
      if (current.exitCode === null && current.signalCode === null) {
        try { current.kill() } catch { /* already gone */ }
      }
    }, 2000)
    if (typeof killTimer.unref === 'function') killTimer.unref()
  }

  function logHealth(reason, status) {
    const tts = status.tts && typeof status.tts === 'object' ? status.tts : {}
    const cerebellum =
      status.cerebellum && typeof status.cerebellum === 'object'
        ? status.cerebellum
        : {}
    const blocks = Number(status.input_blocks || 0)
    const restarts = Number(status.input_restarts || 0)
    const inputAge =
      status.last_input_age_ms === null ||
      status.last_input_age_ms === undefined
        ? 'n/a'
        : `${status.last_input_age_ms}ms`
    const cerebellumLabel = cerebellum.enabled
      ? cerebellum.ready
        ? 'ready'
        : 'warming'
      : 'disabled'
    log(
      `health(${reason}): listening=${status.listening === true} dsh=${status.dsh_mode === true} ` +
        `input="${status.input_device || 'unknown'}" blocks=${blocks} restarts=${restarts} ` +
        `age=${inputAge} cerebellum=${cerebellumLabel} ` +
        `tts=${tts.provider || 'unknown'}${tts.enabled === false ? '(disabled)' : ''}`,
    )
    if (status.listening !== true) {
      log(`health(${reason}): WARNING backend is connected but not listening`)
    }
    if (blocks === 0) {
      log(`health(${reason}): WARNING no microphone blocks received yet`)
    }
    if (cerebellum.enabled && !cerebellum.ready) {
      log(
        `health(${reason}): WARNING local cerebellum is not ready` +
          (cerebellum.error ? `: ${cerebellum.error}` : ''),
      )
    }
    if (tts.enabled === false) {
      log(`health(${reason}): WARNING TTS is disabled`)
    }
  }

  async function verifyStartup() {
    if (disposed || startupCheckRunning) return
    startupCheckRunning = true
    try {
      const attempts = Math.max(1, Math.ceil(STARTUP_WAIT_MS / 1000))
      for (let attempt = 0; attempt < attempts; attempt++) {
        if (disposed) return
        const status = await bridgeStatus(BRIDGE_PORT)
        if (status && status.listening === true) {
          // Let the backend finish loading ASR/VAD and emit initial microphone
          // blocks before reporting the startup snapshot.
          await sleep(1500)
          if (disposed) return
          const latest = (await bridgeStatus(BRIDGE_PORT)) || status
          logHealth('startup', latest)
          return
        }
        await sleep(1000)
      }
      if (!disposed) {
        log(`health(startup): backend did not report listening within ${STARTUP_WAIT_MS / 1000}s`)
      }
    } catch (error) {
      log(`health(startup) failed: ${error?.message || error}`)
    } finally {
      startupCheckRunning = false
    }
  }

  async function recoverBackend(reason) {
    if (disposed || healthRecovering) return
    if (!owned || child === null) {
      log(`health: ${reason}; bridge is not owned by this plugin, not restarting`)
      return
    }
    if (Date.now() < healthRestartAt) return
    healthRestartAt = Date.now() + HEALTH_RESTART_COOLDOWN_MS
    healthRecovering = true
    log(`health: ${reason}; restarting Voice Ring backend`)
    try {
      stopChild()
      await sleep(2500)
      if (!disposed) await ensureStarted()
    } catch (error) {
      log(`health restart failed: ${error?.message || error}`)
    } finally {
      healthRecovering = false
      healthFailureTicks = 0
      healthStallTicks = 0
      healthLastBlocks = null
      healthLastRestarts = null
    }
  }

  async function healthTick() {
    if (disposed || starting || healthRecovering) return
    try {
      const status = await bridgeStatus(BRIDGE_PORT)
      if (!status) {
        healthFailureTicks += 1
        if (healthFailureTicks === 1) {
          log('health: backend status unavailable; will retry')
        }
        if (healthFailureTicks >= 3) {
          healthFailureTicks = 0
          await recoverBackend('backend status unavailable')
        }
        return
      }
      healthFailureTicks = 0
      const blocks = Number(status.input_blocks || 0)
      const restarts = Number(status.input_restarts || 0)
      if (healthLastBlocks !== null && healthLastRestarts !== null) {
        const noBlocks = blocks <= healthLastBlocks
        const restartsGrowing = restarts > healthLastRestarts
        const notListening = status.listening !== true
        if (noBlocks && (restartsGrowing || notListening)) {
          healthStallTicks += 1
          if (healthStallTicks === 1) {
            log(
              `health: microphone input looks stalled (blocks=${blocks} restarts=${restarts}); watching`,
            )
          }
        } else {
          healthStallTicks = 0
        }
      }
      healthLastBlocks = blocks
      healthLastRestarts = restarts
      if (healthStallTicks >= 3) {
        healthStallTicks = 0
        await recoverBackend('microphone input did not recover')
      }
    } catch (error) {
      log(`health check error: ${error?.message || error}`)
    }
  }

  function startHealthMonitor() {
    if (healthTimer !== null) return
    healthTimer = setInterval(() => {
      void healthTick()
    }, HEALTH_INTERVAL_MS)
    if (typeof healthTimer.unref === 'function') healthTimer.unref()
  }

  function stopHealthMonitor() {
    if (healthTimer === null) return
    clearInterval(healthTimer)
    healthTimer = null
  }

  async function ensureStarted() {
    if (disposed || starting || child !== null) return
    starting = true
    try {
      if (await bridgeAlive(BRIDGE_PORT)) {
        log(`using existing Voice Ring 小脑 bridge on 127.0.0.1:${BRIDGE_PORT}`)
        void verifyStartup()
        return
      }
      if (disposed) return
      const entry = path.join(projectDir, 'voice_ring', '__main__.py')
      if (!existsSync(entry)) {
        log(`project entry not found: ${entry}`)
        return
      }
      if (!existsSync(pythonExe)) {
        log(`Python executable not found: ${pythonExe}`)
        return
      }
      const args = ['-m', 'voice_ring', '--dsh-mode', '--watch-stdin', '--dsh-port', String(BRIDGE_PORT)]
      if (dataDir) args.push('--data-dir', dataDir)
      const childEnv = {
        ...process.env,
        PYTHONUNBUFFERED: '1',
        PYTHONIOENCODING: 'utf-8',
        VOICE_RING_CEREBELLUM_ENABLED: cerebellumEnabled ? '1' : '0',
        VOICE_RING_CEREBELLUM_MODEL: cerebellumModel,
        VOICE_RING_CEREBELLUM_HOST: cerebellumHost,
      }
      const spawned = spawn(pythonExe, args, {
        cwd: projectDir,
        env: childEnv,
        stdio: ['pipe', 'pipe', 'pipe'],
        windowsHide: true,
      })
      child = spawned
      owned = true
      log(`started Voice Ring 小脑 backend pid=${spawned.pid}`)
      spawned.stdout?.on('data', (chunk) => {
        for (const line of String(chunk).split(/\r?\n/)) {
          if (line.trim()) console.log(`${PREFIX} ${line}`)
        }
      })
      spawned.stderr?.on('data', (chunk) => {
        for (const line of String(chunk).split(/\r?\n/)) {
          if (line.trim()) console.error(`${PREFIX} ${line}`)
        }
      })
      spawned.stdin?.on('error', () => { /* process ended */ })
      spawned.on('error', (error) => {
        log(`failed to start Voice Ring 小脑: ${error.message}`)
        if (child === spawned) {
          child = null
          owned = false
        }
      })
      spawned.on('exit', (code, signal) => {
        log(`Voice Ring 小脑 backend exited code=${code} signal=${signal}`)
        if (child === spawned) {
          child = null
          owned = false
        }
      })
      void verifyStartup()
    } catch (error) {
      log(`startup error: ${error?.message || error}`)
    } finally {
      starting = false
      if (disposed) stopChild()
    }
  }

  ctx.effect(() => {
    ensureStarted()
    startHealthMonitor()
    return () => {
      disposed = true
      stopHealthMonitor()
      stopChild()
    }
  })
}
