param([string]$ImagePath = '')
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.IRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$null = [Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime]

# 功能：等待Windows异步操作并取得指定类型的结果。
function Wait-WinRt($Operation, [Type]$ResultType) {
    $method = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetGenericArguments().Count -eq 1 -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    } | Select-Object -First 1
    $task = $method.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    $task.GetAwaiter().GetResult()
}

$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$inventory = Get-Content -LiteralPath (Join-Path $projectRoot 'evaluation/reports/image-inventory-v1.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if (-not $ImagePath) {
    $item = $inventory.images | Where-Object { $_.source_id -eq 'jd_third_party_seven_days' -and $_.image_number -eq 1 }
    $ImagePath = Join-Path $projectRoot $item.local_path
} else {
    $resolvedInput = (Resolve-Path -LiteralPath $ImagePath).Path
    $item = $inventory.images | Where-Object {
        (Resolve-Path -LiteralPath (Join-Path $projectRoot $_.local_path)).Path -eq $resolvedInput
    }
}
if (@($item).Count -ne 1) { throw 'Image must match one registered source occurrence' }
$ImagePath = (Resolve-Path -LiteralPath $ImagePath).Path
if (-not $ImagePath.StartsWith($projectRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw 'Image outside project' }
$imageHash = (Get-FileHash -LiteralPath $ImagePath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($imageHash -ne $item.sha256) { throw 'Image hash mismatch' }
$language = New-Object Windows.Globalization.Language('zh-Hans-CN')
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
if ($null -eq $engine) { throw 'Chinese Windows OCR is unavailable' }
$file = Wait-WinRt ([Windows.Storage.StorageFile]::GetFileFromPathAsync($ImagePath)) ([Windows.Storage.StorageFile])
$stream = Wait-WinRt ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
try {
    $decoder = Wait-WinRt ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Wait-WinRt ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    try { $result = Wait-WinRt ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult]) }
    finally { $bitmap.Dispose() }
} finally { $stream.Dispose() }
$lines = @()
foreach ($line in $result.Lines) {
    $words = @()
    foreach ($word in $line.Words) {
        $box = $word.BoundingRect
        $words += [ordered]@{ text=$word.Text; x=$box.X; y=$box.Y; width=$box.Width; height=$box.Height }
    }
    $lines += [ordered]@{ text=$line.Text; words=$words }
}
$timestamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssffffffZ')
$snapshot = Split-Path (Split-Path $ImagePath -Parent) -Parent | Split-Path -Leaf
$folder = Join-Path $projectRoot ("data/processed/" + $item.source_id + '/' + $snapshot + '/image_local_' + $timestamp)
if (Test-Path -LiteralPath $folder) { throw 'Output already exists' }
New-Item -ItemType Directory -Path $folder -Force | Out-Null
$record = [ordered]@{
    method='windows_media_ocr'; language='zh-Hans-CN'; image_path=$item.local_path
    image_sha256=$imageHash; source_url=$item.source_page_url; recognized_at=[DateTime]::UtcNow.ToString('o')
    text=$result.Text; lines=$lines; review_status='pending_image_review'; used_for_retrieval=$false
    note='OCR provides text and coordinates, not verified layout or flow relations.'
}
$utf8 = New-Object System.Text.UTF8Encoding($false)
[IO.File]::WriteAllText((Join-Path $folder 'ocr.json'), ($record | ConvertTo-Json -Depth 12), $utf8)
[IO.File]::WriteAllText((Join-Path $folder 'ocr.txt'), $result.Text, $utf8)
Write-Output $folder
Write-Output ("Recognized lines: " + $lines.Count)
