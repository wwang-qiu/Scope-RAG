# 功能：隐藏读取本机密钥并启动网页后端；重载为可选参数，默认使用稳定单进程。
param([switch]$Reload)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$previousKey = $env:DEEPSEEK_API_KEY
$previousPythonPath = $env:PYTHONPATH
Push-Location $projectRoot
try {
    if ([string]::IsNullOrWhiteSpace($env:DEEPSEEK_API_KEY)) {
        $secret = Read-Host 'DeepSeek API Key (hidden)' -AsSecureString
        $env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
    }
    if ([string]::IsNullOrWhiteSpace($env:DEEPSEEK_API_KEY)) {
        throw 'API Key is empty.'
    }
    $env:PYTHONPATH = Join-Path $projectRoot 'src'
    $serverArgs = @('-m', 'uvicorn', 'scope_rag.main:app', '--host', '127.0.0.1', '--port', '8002')
    if ($Reload) { $serverArgs += @('--reload', '--reload-dir', (Join-Path $projectRoot 'src')) }
    & (Join-Path $projectRoot '.venv\Scripts\python.exe') @serverArgs
    if ($LASTEXITCODE -ne 0) { throw 'Backend stopped. Check the server error above.' }
} finally {
    $env:DEEPSEEK_API_KEY = $previousKey
    $env:PYTHONPATH = $previousPythonPath
    Remove-Variable secret -ErrorAction SilentlyContinue
    Pop-Location
}
