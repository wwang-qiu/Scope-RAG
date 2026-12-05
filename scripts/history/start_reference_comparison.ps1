# 隐藏读取密钥并运行独立三组生成评测，结束后恢复环境。
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$previousKey = $env:DEEPSEEK_API_KEY
$previousPath = $env:PYTHONPATH
Push-Location $projectRoot
try {
    if (-not (Test-Path 'evaluation/reports/reference_comparison/config.json')) { throw 'Run prepare first.' }
    Write-Host '100 cases x 3 arms; generation, judging and corrections incur API charges.'
    Write-Host 'Attempts are saved; failures are not automatically retried.'
    if ([string]::IsNullOrWhiteSpace($env:DEEPSEEK_API_KEY)) {
        $secret = Read-Host 'DeepSeek API Key (hidden)' -AsSecureString
        $env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
    }
    $env:PYTHONPATH = (Join-Path $projectRoot 'src') + ';' + (Join-Path $projectRoot 'scripts/history')
    $env:PYTHONIOENCODING = 'utf-8'
    & (Join-Path $projectRoot '.venv\Scripts\python.exe') scripts/history/run_reference_comparison.py generation
    if ($LASTEXITCODE -ne 0) { throw 'Stopped. Existing records preserved.' }
} finally {
    $env:DEEPSEEK_API_KEY = $previousKey
    $env:PYTHONPATH = $previousPath
    Remove-Variable secret -ErrorAction SilentlyContinue
    Pop-Location
}
