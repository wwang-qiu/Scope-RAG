# 隐藏读取密钥并运行独立三组生成评测，结束后恢复环境。
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$previousKey = $env:DEEPSEEK_API_KEY
$previousPath = $env:PYTHONPATH
Push-Location $projectRoot
try {
    if (-not (Test-Path 'evaluation/reports/acceptance100/evidence-freeze.json')) { throw 'Run prepare first.' }
    Write-Host 'Follow up only first-attempt generation failures; about 3-4 API calls per failed answer.'
    Write-Host 'Attempts are saved; failures are not automatically retried.'
    if ([string]::IsNullOrWhiteSpace($env:DEEPSEEK_API_KEY)) {
        $secret = Read-Host 'DeepSeek API Key (hidden)' -AsSecureString
        $env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
    }
    $env:PYTHONPATH = (Join-Path $projectRoot 'src') + ';' + (Join-Path $projectRoot 'scripts')
    $env:PYTHONIOENCODING = 'utf-8'
    & (Join-Path $projectRoot '.venv\Scripts\python.exe') scripts/followup_acceptance100.py
    if ($LASTEXITCODE -ne 0) { throw 'Stopped. Existing records preserved.' }
} finally {
    $env:DEEPSEEK_API_KEY = $previousKey
    $env:PYTHONPATH = $previousPath
    Remove-Variable secret -ErrorAction SilentlyContinue
    Pop-Location
}
