# 隐藏读取密钥并运行独立三组生成评测，结束后恢复环境。
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$previousKey = $env:DEEPSEEK_API_KEY
$previousPath = $env:PYTHONPATH
Push-Location $projectRoot
try {
    if (-not (Test-Path 'evaluation/reports/review_axes_calibration/config.json')) { throw 'Run prepare first.' }
    Write-Host 'Calibration: 9 saved answers, 18 paid review calls; prior failed pilot preserved.'
    Write-Host 'Attempts are saved; failures are not automatically retried.'
    if ([string]::IsNullOrWhiteSpace($env:DEEPSEEK_API_KEY)) {
        $secret = Read-Host 'DeepSeek API Key (hidden)' -AsSecureString
        $env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
    }
    $env:PYTHONPATH = (Join-Path $projectRoot 'src') + ';' + (Join-Path $projectRoot 'scripts/history')
    $env:PYTHONIOENCODING = 'utf-8'
    & (Join-Path $projectRoot '.venv\Scripts\python.exe') scripts/history/review_reference_axes.py review --set calibration
    if ($LASTEXITCODE -ne 0) { throw 'Stopped. Existing records preserved.' }
} finally {
    $env:DEEPSEEK_API_KEY = $previousKey
    $env:PYTHONPATH = $previousPath
    Remove-Variable secret -ErrorAction SilentlyContinue
    Pop-Location
}
