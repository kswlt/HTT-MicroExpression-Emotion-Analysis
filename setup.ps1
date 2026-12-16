$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    Get-Command ffprobe,ffmpeg | Out-Null
    if (!(Test-Path '.venv/Scripts/python.exe')) {py -3.11 -m venv .venv}
    .venv/Scripts/python.exe -m pip install -r requirements.lock
    if ($LASTEXITCODE -ne 0) {throw 'Environment setup failed'}
    foreach ($dir in 'input','models','output','tmp') {
        if (!(Test-Path $dir)) {New-Item -ItemType Directory $dir | Out-Null}
    }
    $model='models/face_landmarker.task'
    if (!(Test-Path $model)) {
        curl.exe --ssl-revoke-best-effort -LsSf 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -o $model
    }
    if ((Get-FileHash $model).Hash -ne '64184E229B263107BC2B804C6625DB1341FF2BB731874B0BCC2FE6544E0BC9FF') {throw 'Model hash mismatch'}
} finally {Pop-Location}
