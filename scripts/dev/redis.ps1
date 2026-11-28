<#
.SYNOPSIS
  Runs Redis locally on Windows without Docker (Kortex dev).

.DESCRIPTION
  Downloads a Windows build of Redis into .devtools/redis/<version> on first run,
  then starts it with the settings BullMQ needs (ADR-004): noeviction, localhost
  only, and append-only persistence in .data/redis.

  The binary comes from the community project redis-windows/redis-windows (an
  msys2 build). It's fine for development; production uses the official
  redis:7-alpine image via docker-compose.yml.

.EXAMPLE
  ./scripts/dev/redis.ps1
  ./scripts/dev/redis.ps1 -Port 6380
#>
param(
    [int]$Port = 6379,
    [string]$Version = "8.12.0"
)

$ErrorActionPreference = "Stop"
$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$installDir = Join-Path $repoRoot ".devtools\redis\$Version"
$dataDir = Join-Path $repoRoot ".data\redis"

$server = Get-ChildItem $installDir -Recurse -Filter redis-server.exe -ErrorAction SilentlyContinue |
    Select-Object -First 1

if (-not $server) {
    $zipName = "Redis-$Version-Windows-x64-msys2.zip"
    $url = "https://github.com/redis-windows/redis-windows/releases/download/$Version/$zipName"
    $zipPath = Join-Path $installDir $zipName
    New-Item -ItemType Directory -Force $installDir | Out-Null
    Write-Host "Downloading Redis $Version (~15 MB) from $url"
    Invoke-WebRequest $url -OutFile $zipPath
    Expand-Archive $zipPath -DestinationPath $installDir -Force
    Remove-Item $zipPath
    $server = Get-ChildItem $installDir -Recurse -Filter redis-server.exe | Select-Object -First 1
}

New-Item -ItemType Directory -Force $dataDir | Out-Null
Write-Host "Starting Redis on 127.0.0.1:$Port (data: $dataDir). Ctrl+C to stop."

# Run from the data dir with a relative --dir: the msys2 build expects POSIX-style paths.
Push-Location $dataDir
try {
    & $server.FullName `
        --port $Port `
        --bind 127.0.0.1 `
        --dir . `
        --appendonly yes `
        --maxmemory-policy noeviction
}
finally {
    Pop-Location
}
