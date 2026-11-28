$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$modelDir = Join-Path $project 'models'
$download = Join-Path $modelDir ('best.' + [guid]::NewGuid().ToString('N') + '.partial')
$server = 'root@47.117.181.238'
$connectionOptions = @('-4', '-o', 'IPQoS=none', '-o', 'BatchMode=yes',
    '-o', 'ConnectTimeout=15', '-o', 'StrictHostKeyChecking=yes')
$remoteFile = $null

New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
try {
    # Export one consistent incumbent while training continues to publish new weights.
    $exportCommand = @'
set -eu
model=/root/ChineseChess/runs/cpu-20261127-continuous/best.safetensors
snapshot=$(mktemp /tmp/xiangqi-best.XXXXXXXX.safetensors)
cp -- "$model" "$snapshot"
sha256sum "$snapshot"
'@
    $result = & ssh @connectionOptions $server $exportCommand
    if ($LASTEXITCODE -ne 0) { throw 'SSH export failed. Check server connectivity.' }
    $match = [regex]::Match(($result -join "`n"), '(?m)^([0-9a-f]{64})\s+(/tmp/xiangqi-best\.[A-Za-z0-9]+\.safetensors)\s*$')
    if (-not $match.Success) { throw 'The server did not return a valid model checksum.' }
    $expectedHash = $match.Groups[1].Value
    $remoteFile = $match.Groups[2].Value
    & scp @connectionOptions "${server}:$remoteFile" $download
    if ($LASTEXITCODE -ne 0) { throw 'Model download failed.' }
    if ((Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash.ToLowerInvariant() -ne $expectedHash) {
        throw 'Model checksum mismatch. Please download again.'
    }
    $python = 'F:\Anaconda\envs\mcm\python.exe'
    Push-Location $project
    try {
        & $python -B -c 'import sys; from pathlib import Path; from xiangqi.inference import load_neural_agent; agent=load_neural_agent(Path(sys.argv[1]),0); print("Verified model epoch",agent.epoch)' $download
        if ($LASTEXITCODE -ne 0) { throw 'The downloaded model failed local inference validation.' }
        & $python -B -c 'import os,sys; os.replace(sys.argv[1],sys.argv[2])' $download (Join-Path $modelDir 'best.safetensors')
        if ($LASTEXITCODE -ne 0) { throw 'Cannot publish the verified model locally.' }
    }
    finally { Pop-Location }
    Write-Host "Ready: $(Join-Path $modelDir 'best.safetensors')"
    Write-Host 'Start the game using the existing launcher.'
}
finally {
    if (Test-Path -LiteralPath $download) { Remove-Item -LiteralPath $download }
    if ($remoteFile) { & ssh @connectionOptions $server "rm -- '$remoteFile'" }
}
