# Builds dist\downloader\downloader.exe and a zip for a GitHub release.
# Build output goes outside the repo; set DOWNLOADER_BUILD to choose where (default: .\build).
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$out = if ($env:DOWNLOADER_BUILD) { $env:DOWNLOADER_BUILD } else { Join-Path $repo "build" }
$version = (Select-String -Path (Join-Path $repo "pyproject.toml") -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value
$python = Join-Path $repo ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) { $python = "python" }

Push-Location $repo
try {
    # Absolute paths: PyInstaller resolves relative ones from --specpath.
    $assets = Join-Path $repo "downloader\ui\assets"
    & $python -m PyInstaller --noconfirm --clean --windowed --name downloader `
        --icon (Join-Path $assets "app.ico") `
        --add-data "$assets;downloader\ui\assets" `
        --collect-binaries imageio_ffmpeg `
        --collect-submodules yt_dlp `
        --exclude-module sklearn --exclude-module numpy --exclude-module scipy `
        --distpath (Join-Path $out "dist") `
        --workpath (Join-Path $out "work") `
        --specpath (Join-Path $out "work") `
        (Join-Path $repo "scripts\launcher.py")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }

    # Drops GPL-only Qt files; the licence notices go in the app folder, so the zip and the installer both carry them.
    & $python (Join-Path $repo "scripts\finish_build.py") (Join-Path $out "dist\downloader")
    if ($LASTEXITCODE -ne 0) { throw "Finishing the build failed" }

    $zip = Join-Path $out "dist\downloader-$version-windows.zip"
    if (Test-Path $zip) { Remove-Item $zip }
    Compress-Archive -Path (Join-Path $out "dist\downloader") -DestinationPath $zip
    Write-Host "Built $zip"

    # The installer needs Inno Setup's ISCC.exe: set INNO_ISCC to its path, or have it on PATH.
    $iscc = if ($env:INNO_ISCC) { $env:INNO_ISCC } else { (Get-Command ISCC.exe -ErrorAction SilentlyContinue).Source }
    if ($iscc) {
        & $iscc "/DAppVersion=$version" "/DDistDir=$(Join-Path $out 'dist\downloader')" "/O$(Join-Path $out 'dist')" `
            (Join-Path $repo "scripts\installer.iss")
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup failed" }
        Write-Host "Built $(Join-Path $out "dist\Downloader-Setup-$version.exe")"
    }
    else {
        Write-Host "Skipped the installer: Inno Setup's ISCC.exe not found (set INNO_ISCC)."
    }
}
finally {
    Pop-Location
}
