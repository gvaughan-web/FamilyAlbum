# Family Album starter for Windows. Run by "Family Album.bat".
# Starts the Family Album container in Docker and opens the app in your browser.
# After the first start you can also start and stop "family-album" from Docker Desktop.
# (Plain ASCII on purpose: Windows PowerShell 5.1 misreads other characters.)
param([switch]$Change, [switch]$Purge)

$Image     = 'ghcr.io/gvaughan-web/familyalbum:latest'
$Models    = 'familyalbum_models'
$Box       = 'family-album'
$Port      = 8765
$SettingsDir  = Join-Path $env:LOCALAPPDATA 'FamilyAlbum'
$SettingsFile = Join-Path $SettingsDir 'settings.json'
$script:Cfg = $null

function Say($text, $color = 'Gray') { Write-Host $text -ForegroundColor $color }
function Pause-End { Write-Host ''; [void](Read-Host 'Press Enter to close this window') }

function Pick-Folder($prompt) {
    Add-Type -AssemblyName System.Windows.Forms
    $d = New-Object System.Windows.Forms.FolderBrowserDialog
    $d.Description = $prompt
    $d.ShowNewFolderButton = $true
    $top = New-Object System.Windows.Forms.Form -Property @{ TopMost = $true }
    if ($d.ShowDialog($top) -eq [System.Windows.Forms.DialogResult]::OK) { return $d.SelectedPath }
    return $null
}

function Is-Inside($child, $parent) {
    $c = [IO.Path]::GetFullPath($child).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    $p = [IO.Path]::GetFullPath($parent).TrimEnd('\', '/') + [IO.Path]::DirectorySeparatorChar
    return $c.StartsWith($p, [StringComparison]::OrdinalIgnoreCase)
}

function Load-Settings {
    if (Test-Path -LiteralPath $SettingsFile) {
        try {
            $c = Get-Content -LiteralPath $SettingsFile -Raw | ConvertFrom-Json
            if ($c.scans -and $c.project -and (Test-Path -LiteralPath $c.scans) -and (Test-Path -LiteralPath $c.project)) {
                $script:Cfg = $c
                return $true
            }
        } catch { }
    }
    return $false
}

function Choose-Folders {
    Say ''
    Say 'Two folders are needed. A window will open for each one.' 'Cyan'
    Say '  1. The folder that holds your scans. It is only ever read, never changed.'
    Say '  2. A separate, empty folder for the results (library, videos, your decisions).'
    Say ''
    while ($true) {
        $scans = Pick-Folder 'Step 1 of 2: choose the folder that holds your SCANS'
        if (-not $scans) { Say 'No folder chosen.' 'Yellow'; return $false }
        $project = Pick-Folder 'Step 2 of 2: choose (or make) an EMPTY folder for the RESULTS. Not inside the scans folder.'
        if (-not $project) { Say 'No folder chosen.' 'Yellow'; return $false }
        if ((Is-Inside $project $scans) -or (Is-Inside $scans $project)) {
            Say 'The results folder and the scans folder must be separate (neither inside the other). Please choose again.' 'Yellow'
            continue
        }
        break
    }
    New-Item -ItemType Directory -Force -Path $SettingsDir | Out-Null
    $script:Cfg = [pscustomobject]@{ scans = $scans; project = $project }
    $script:Cfg | ConvertTo-Json | Set-Content -LiteralPath $SettingsFile -Encoding UTF8
    Say "Scans:   $scans" 'Green'
    Say "Results: $project" 'Green'
    return $true
}

function Ensure-Docker {
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        Say 'Docker Desktop is not installed.' 'Yellow'
        Say 'The download page will open. Install it, restart the PC if asked, then double-click Family Album again.'
        Start-Process 'https://www.docker.com/products/docker-desktop/'
        return $false
    }
    & docker info *> $null
    if ($LASTEXITCODE -eq 0) { return $true }
    Say 'Starting Docker Desktop (this can take a minute or two)...' 'Cyan'
    $exe = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
    if (Test-Path -LiteralPath $exe) { Start-Process -FilePath $exe }
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 3
        & docker info *> $null
        if ($LASTEXITCODE -eq 0) { return $true }
        Write-Host '.' -NoNewline
    }
    Say ''
    Say 'Docker Desktop did not start. Open Docker Desktop from the Start menu, wait until it says it is running, then try again.' 'Yellow'
    return $false
}

function Get-Image {
    Say 'Getting the latest Family Album (about 1.5 GB the first time, quick after that)...' 'Cyan'
    & docker pull $Image
    if ($LASTEXITCODE -eq 0) { return $true }
    if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'Dockerfile')) {
        Say 'Download not available, so building it on this PC instead (several minutes, once)...' 'Cyan'
        & docker build -t $Image $PSScriptRoot
        if ($LASTEXITCODE -eq 0) { return $true }
    }
    & docker image inspect $Image *> $null
    if ($LASTEXITCODE -eq 0) { Say 'Could not update, so using the copy already on this PC.' 'Yellow'; return $true }
    Say 'Could not get the Family Album image. Check the internet connection and try again.' 'Yellow'
    return $false
}

function Box-State {
    $state = & docker inspect -f '{{.State.Status}}' $Box 2>$null
    if ($LASTEXITCODE -ne 0) { return 'missing' }
    return ("$state").Trim()
}

function Start-Box {
    $all = @('run', '-d', '--name', $Box, '--restart', 'unless-stopped', '-p', "127.0.0.1:${Port}:8765",
             '-v', "$($script:Cfg.scans):/scans:ro", '-v', "$($script:Cfg.project):/project", '-v', "${Models}:/models", $Image)
    & docker @all | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Wait-App {
    $url = "http://localhost:$Port"
    for ($i = 0; $i -lt 60; $i++) {
        try { Invoke-WebRequest -Uri "$url/api/job" -UseBasicParsing -TimeoutSec 3 | Out-Null; return $true } catch { }
        Start-Sleep -Milliseconds 750
    }
    return $false
}

# Moves the scans you flagged for deletion in the app out of the scans folder, into
# "deleted-scans" inside the results folder (same sub-folders). Nothing is destroyed:
# delete that folder yourself when you are sure.
function Purge-Flagged {
    Say 'FAMILY ALBUM - remove flagged scans' 'Cyan'
    if (-not (Load-Settings)) { Say 'Family Album has not been set up on this PC yet. Start it once first.' 'Yellow'; Pause-End; return }
    $url = "http://localhost:$Port"
    try { $todo = Invoke-RestMethod -Uri "$url/api/trash" -TimeoutSec 20 }
    catch { Say 'Family Album is not running. Start it first (double-click Family Album), then run this again.' 'Yellow'; Pause-End; return }
    $scans = @($todo.scans)
    $parts = @($todo.parts)
    if ($scans.Count -eq 0 -and $parts.Count -eq 0) { Say 'Nothing is flagged for deletion.' 'Green'; Pause-End; return }
    $hold = Join-Path $script:Cfg.project 'deleted-scans'
    Say ''
    Say "$($scans.Count) scans are flagged for deletion. They will be MOVED" 'Yellow'
    Say "  from  $($script:Cfg.scans)"
    Say "  to    $hold"
    Say 'and their copies in the library will be removed. The first few:'
    $scans | Select-Object -First 8 | ForEach-Object { Say "    $_" }
    if ($parts.Count -gt 0) { Say "$($parts.Count) flagged pictures were cut from album pages: only their library copies go, the page scans stay." }
    Say ''
    $answer = Read-Host 'Type YES to go ahead, anything else to cancel'
    if ($answer -cne 'YES') { Say 'Cancelled. Nothing was changed.' 'Green'; Pause-End; return }
    try { Invoke-RestMethod -Uri "$url/api/trash/library" -Method Post -ContentType 'application/json' -Body '{}' -TimeoutSec 120 | Out-Null } catch { }
    $moved = New-Object System.Collections.Generic.List[string]
    $failed = 0
    foreach ($rel in $scans) {
        $src = Join-Path $script:Cfg.scans ($rel -replace '/', '\')
        $dst = Join-Path $hold ($rel -replace '/', '\')
        if (-not (Is-Inside $src $script:Cfg.scans)) { $failed++; continue }
        try {
            if (Test-Path -LiteralPath $src) {
                New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
                Move-Item -LiteralPath $src -Destination $dst -Force
            }
            $moved.Add($rel)
        } catch { Say "  could not move $rel : $($_.Exception.Message)" 'Yellow'; $failed++ }
    }
    if ($moved.Count -gt 0) {
        $body = @{ files = @($moved) } | ConvertTo-Json -Compress
        try { Invoke-RestMethod -Uri "$url/api/trash/removed" -Method Post -ContentType 'application/json; charset=utf-8' -Body ([Text.Encoding]::UTF8.GetBytes($body)) -TimeoutSec 300 | Out-Null }
        catch { Say 'The scans were moved, but the app could not be told. Press Analyse in the app to catch up.' 'Yellow' }
    }
    Say ''
    Say "$($moved.Count) scans moved to $hold" 'Green'
    if ($failed -gt 0) { Say "$failed could not be moved (see above)." 'Yellow' }
    Say 'Look through that folder, then delete it yourself when you are sure.'
    Pause-End
}

function Main {
    Say 'FAMILY ALBUM' 'Cyan'
    if (-not (Ensure-Docker)) { Pause-End; return }
    & docker rm -f 'familyalbum-review' *> $null      # left over from the earlier menu version

    $state = Box-State
    if ($Change -or -not (Load-Settings)) {
        if (-not (Choose-Folders)) { Pause-End; return }
        if ($state -ne 'missing') { & docker rm -f $Box *> $null }
        $state = 'missing'
    }

    if ($state -eq 'missing') {
        if (-not (Get-Image)) { Pause-End; return }
        Say 'Starting Family Album...' 'Cyan'
        if (-not (Start-Box)) { Say 'Docker could not start it. The message above says why.' 'Yellow'; Pause-End; return }
    } elseif ($state -ne 'running') {
        Say 'Starting Family Album...' 'Cyan'
        & docker start $Box | Out-Null
    }

    if (-not (Wait-App)) {
        Say 'Family Album did not come up. Its last messages:' 'Yellow'
        & docker logs --tail 40 $Box
        Pause-End
        return
    }
    Start-Process "http://localhost:$Port"
    Say ''
    Say "Family Album is open in your browser: http://localhost:$Port" 'Green'
    Say "Scans:   $($script:Cfg.scans)"
    Say "Results: $($script:Cfg.project)"
    Say ''
    Say 'It keeps running in Docker. In Docker Desktop, under Containers, "family-album" has Stop, Start and Logs.'
    Say 'This window can be closed.'
    Start-Sleep -Seconds 8
}

if ($MyInvocation.InvocationName -ne '.') { if ($Purge) { Purge-Flagged } else { Main } }
