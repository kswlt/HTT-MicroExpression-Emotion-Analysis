param([int]$Port=8765)
$ErrorActionPreference='Stop'
$homeUrl="http://127.0.0.1:$Port/"
$python=Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (!(Test-Path $python)){throw 'Run setup.ps1 first'}
try {$reply=Invoke-WebRequest -Uri $homeUrl -UseBasicParsing -TimeoutSec 2} catch {$reply=$null}
if (!$reply) {
    $process=Start-Process -FilePath $python -ArgumentList @('scripts/serve.py',$Port) -WindowStyle Hidden -WorkingDirectory $PSScriptRoot -PassThru
    Start-Sleep -Milliseconds 900
    $reply=Invoke-WebRequest -Uri $homeUrl -UseBasicParsing -TimeoutSec 4
    Write-Output "PID $($process.Id)"
}
if ($reply.Content -notmatch 'Astra'){throw 'Port unavailable. Choose -Port 8766'}
Write-Output $homeUrl
