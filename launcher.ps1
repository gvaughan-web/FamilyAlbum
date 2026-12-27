# Family Album launcher for Windows. Started by "Family Album.bat".
# Runs everything inside Docker, so the only thing to install is Docker Desktop.
# (Plain ASCII on purpose: Windows PowerShell 5.1 misreads other characters.)

$Image     = 'ghcr.io/gvaughan-web/familyalbum:latest'
$Models    = 'familyalbum_models'
$ReviewBox = 'familyalbum-review'
$Port      = 8765
$SettingsDir  = Join-Path $env:LOCALAPPDATA 'FamilyAlbum'
$SettingsFile = Join-Path $SettingsDir 'settings.json'
$script:Cfg = $null

function Say($text, $color = 'Gray') { Write-Host $text -ForegroundColor $color }
function Pause-Menu { Write-Host ''; [void](Read-Host 'Press Enter to go back to the menu') }

function Pick-Folder($prompt) {
    Add-Type -AssemblyName System.Windows.Forms
    $d = New-Object System.Windows.Forms.FolderBrowserDialog
    $d.Description = $prompt
    $d.ShowNewFolderButton = $true
    $top = New-Object System.Windows.Forms.Form -Property @{ TopMost = $true }
    if ($d.ShowDialog($top) -eq [System.Windows.Forms.DialogResult]::OK) { return $d.SelectedPath }
    return $null
}

function Pick-File($prompt, $filter) {
    Add-Type -AssemblyName System.Windows.Forms
    $d = New-Object System.Windows.Forms.OpenFileDialog
    $d.Title = $prompt
    $d.Filter = $filter
    $top = New-Object System.Windows.Forms.Form -Property @{ TopMost = $true }
    if ($d.ShowDialog($top) -eq [System.Windows.Forms.DialogResult]::OK) { return $d.FileName }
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

function Get-Image($force) {
    if (-not $force) {
        & docker image inspect $Image *> $null
        if ($LASTEXITCODE -eq 0) { return $true }
    }
    Say 'Downloading Family Album (about 1.5 GB the first time)...' 'Cyan'
    & docker pull $Image
    if ($LASTEXITCODE -eq 0) { return $true }
    if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'Dockerfile')) {
        Say 'Download not available, so building it on this PC instead (several minutes, once)...' 'Cyan'
        & docker build -t $Image $PSScriptRoot
        if ($LASTEXITCODE -eq 0) { return $true }
    }
    Say 'Could not get the Family Album image. Check the internet connection and try again.' 'Yellow'
    return $false
}

function Mounts {
    return @('-v', "$($script:Cfg.scans):/scans:ro", '-v', "$($script:Cfg.project):/project", '-v', "${Models}:/models")
}

function Run-Farchive {
    param([string[]]$Command, [string[]]$Extra = @())
    $all = @('run', '--rm', '-it') + (Mounts) + $Extra + @($Image) + $Command
    & docker @all
    if ($LASTEXITCODE -ne 0) { Say "That step stopped with an error (code $LASTEXITCODE). The message above says why." 'Yellow' }
}

function Start-Review {
    & docker rm -f $ReviewBox *> $null
    $all = @('run', '-d', '--name', $ReviewBox, '-p', "127.0.0.1:${Port}:8765") + (Mounts) + @($Image, 'review', '--no-browser')
    & docker @all | Out-Null
    if ($LASTEXITCODE -ne 0) { Say 'Could not start the review screen. The message above says why.' 'Yellow'; return }
    $url = "http://localhost:$Port"
    $up = $false
    for ($i = 0; $i -lt 40; $i++) {
        Start-Sleep -Milliseconds 750
        try { Invoke-WebRequest -Uri "$url/api/items" -UseBasicParsing -TimeoutSec 3 | Out-Null; $up = $true; break } catch { }
    }
    if (-not $up) {
        Say 'The review screen did not come up. Its messages:' 'Yellow'
        & docker logs --tail 30 $ReviewBox
        & docker rm -f $ReviewBox *> $null
        return
    }
    Start-Process $url
    Say "The review screen is open in your browser: $url" 'Green'
    [void](Read-Host 'Leave this window open while you review. Press Enter here when you are finished')
    & docker rm -f $ReviewBox *> $null
}

function Make-Video($person) {
    $cmd = @('video')
    if ($person) {
        $name = Read-Host 'Whose video? Type the name exactly as on the People page'
        if (-not $name) { return }
        $cmd += @('--person', $name)
    } else {
        $title = Read-Host 'Title for the opening card (press Enter for "Our Family")'
        if (-not $title) { $title = 'Our Family' }
        $cmd += @('--title', $title)
    }
    $extra = @()
    $want = Read-Host 'Add music? Type Y to choose a music file, or press Enter for none'
    if ($want -match '^[Yy]') {
        $music = Pick-File 'Choose a music file' 'Audio|*.mp3;*.m4a;*.wav;*.aac;*.flac;*.ogg|All files|*.*'
        if ($music) {
            $extra = @('-v', "$(Split-Path -Parent $music):/music:ro")
            $cmd += @('--music', "/music/$(Split-Path -Leaf $music)")
        }
    }
    Run-Farchive -Command $cmd -Extra $extra
    Say "Videos are saved in: $(Join-Path $script:Cfg.project 'library')" 'Green'
}

function Show-Menu {
    Clear-Host
    Say 'FAMILY ALBUM' 'Cyan'
    Say "Scans:   $($script:Cfg.scans)"
    Say "Results: $($script:Cfg.project)"
    Say ''
    Say 'Do these in order the first time:'
    Say '  1  Analyse the scans        (finds rotation, crop and colour fixes; changes nothing)'
    Say '  2  Review in the browser    (approve, adjust or reject each picture; name people)'
    Say '  3  Find faces               (then name them: option 2, People tab)'
    Say '  4  Build the library        (writes the organised pictures)'
    Say '  5  Make the family video'
    Say '  6  Make one person''s video'
    Say ''
    Say '  7  Show progress'
    Say '  8  Open the library folder'
    Say '  9  Change folders'
    Say '  U  Update Family Album'
    Say '  Q  Quit'
    Say ''
}

function Main {
    if (-not (Ensure-Docker)) { Pause-Menu; return }
    if (-not (Load-Settings)) { if (-not (Choose-Folders)) { Pause-Menu; return } }
    if (-not (Get-Image $false)) { Pause-Menu; return }
    while ($true) {
        Show-Menu
        $choice = (Read-Host 'Type a number and press Enter').Trim().ToUpper()
        switch ($choice) {
            '1' { Run-Farchive -Command @('analyze'); Pause-Menu }
            '2' { Start-Review }
            '3' { Run-Farchive -Command @('faces'); Pause-Menu }
            '4' { Run-Farchive -Command @('export'); Pause-Menu }
            '5' { Make-Video $false; Pause-Menu }
            '6' { Make-Video $true; Pause-Menu }
            '7' { Run-Farchive -Command @('status'); Pause-Menu }
            '8' {
                $lib = Join-Path $script:Cfg.project 'library'
                if (Test-Path -LiteralPath $lib) { Start-Process explorer.exe $lib } else { Say 'No library yet. Run option 4 first.' 'Yellow'; Pause-Menu }
            }
            '9' { [void](Choose-Folders); Pause-Menu }
            'U' { [void](Get-Image $true); Pause-Menu }
            'Q' { return }
            default { }
        }
    }
}

if ($MyInvocation.InvocationName -ne '.') { Main }
