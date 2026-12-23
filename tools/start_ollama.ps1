$ErrorActionPreference = 'Stop'
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:OLLAMA_KEEP_ALIVE = '30m'
$env:OLLAMA_CONTEXT_LENGTH = '16384'
$ollama = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $ollama) {
    Write-Error '未找到 ollama。请先安装 Ollama 并把 ollama 加入 PATH。'
    exit 1
}
& $ollama.Source serve
