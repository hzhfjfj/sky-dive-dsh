/**
 * Host side of the Voice Ring DSH bundle.
 *
 * It owns the Voice Ring backend process: when this bundle is active it starts
 * `python -m voice_ring --dsh-mode` (headless ASR + TTS + local HTTP bridge),
 * and stops it again when the plugin unloads. If a bridge is already running
 * (for example one started manually), it attaches to that bridge instead of
 * spawning a second instance.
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
const DEFAULT_PYTHON = '.venv\\Scripts\\python.exe'
const DEFAULT_CEREBELLUM_MODEL = 'qwen3.5:4b'
const DEFAULT_CEREBELLUM_HOST = 'http://127.0.0.1:11434'
const PREFIX = '[voice-ring-cerebellum]'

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

  async function ensureStarted() {
    if (disposed || starting || child !== null) return
    starting = true
    try {
      if (await bridgeAlive(BRIDGE_PORT)) {
        log(`using existing Voice Ring 小脑 bridge on 127.0.0.1:${BRIDGE_PORT}`)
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
    } catch (error) {
      log(`startup error: ${error?.message || error}`)
    } finally {
      starting = false
      if (disposed) stopChild()
    }
  }

  ctx.effect(() => {
    ensureStarted()
    return () => {
      disposed = true
      stopChild()
    }
  })
}
