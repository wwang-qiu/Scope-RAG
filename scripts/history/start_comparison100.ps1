# 功能：隐藏读取密钥，运行冻结100题的两套生成与评审，退出后恢复原进程环境。
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$previousKey = $env:DEEPSEEK_API_KEY
$previousPythonPath = $env:PYTHONPATH
Push-Location $projectRoot
try {
    if (-not (Test-Path -LiteralPath 'evaluation/reports/comparison100/retrieval.json')) {
        throw 'Retrieval comparison is not ready. Keep the frozen cases unchanged.'
    }
    Write-Host '100 cases x 2 arms. Generation and model judging may incur API charges.'
    Write-Host 'Completed attempts are preserved. Rerun resumes only unattempted items.'
    if ([string]::IsNullOrWhiteSpace($env:DEEPSEEK_API_KEY)) {
        $secret = Read-Host 'DeepSeek API Key (hidden)' -AsSecureString
        $env:DEEPSEEK_API_KEY = [System.Net.NetworkCredential]::new('', $secret).Password
    }
    if ([string]::IsNullOrWhiteSpace($env:DEEPSEEK_API_KEY)) { throw 'API Key is empty.' }
    $env:PYTHONPATH = (Join-Path $projectRoot 'src') + ';' + (Join-Path $projectRoot 'scripts/history')
    $env:PYTHONIOENCODING = 'utf-8'
    & (Join-Path $projectRoot '.venv\Scripts\python.exe') scripts/history/run_comparison100.py generation
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation stopped; previous attempts are saved.' }
} finally {
    $env:DEEPSEEK_API_KEY = $previousKey
    $env:PYTHONPATH = $previousPythonPath
    Remove-Variable secret -ErrorAction SilentlyContinue
    Pop-Location
}
