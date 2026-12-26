# Installs SprintSplit on Windows, or updates it: the latest release with exactly the versions it was tested
# with, and an entry in the start menu.
& {
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"
    function Test-Exit { if ($LASTEXITCODE -ne 0) { throw "The installation failed." } }

    $repository = "https://github.com/ErdlePa/SprintSplit"
    $archive = $env:SPRINTSPLIT_ARCHIVE # another source archive (a zip file), for tests
    $version = "0.0.0"
    $work = Join-Path ([IO.Path]::GetTempPath()) ([IO.Path]::GetRandomFileName())
    New-Item -ItemType Directory $work | Out-Null
    try {
        if (-not $archive) {
            $release = Invoke-RestMethod "https://api.github.com/repos/ErdlePa/SprintSplit/releases/latest"
            $version = $release.tag_name.TrimStart("v")
            $archive = Join-Path $work "source.zip"
            Invoke-WebRequest "$repository/archive/refs/tags/$($release.tag_name).zip" -OutFile $archive -UseBasicParsing
        }

        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            Write-Host "Installing uv, which brings Python along..."
            Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
            $env:Path = "$HOME\.local\bin;$env:Path"
        }

        Write-Host "Installing SprintSplit $version..."
        Expand-Archive $archive (Join-Path $work "unpacked")
        $source = (Get-ChildItem (Join-Path $work "unpacked") -Directory)[0].FullName
        $versions = Join-Path $work "versions.txt"
        $env:SETUPTOOLS_SCM_PRETEND_VERSION = $version # the archive has no Git history to tell it
        uv export --quiet --directory $source --locked --no-dev --no-emit-project --no-hashes --output-file $versions
        Test-Exit
        uv tool install --force --compile-bytecode --python 3.13 --constraints $versions $source
        Test-Exit
        uv tool update-shell --quiet
        Write-Host "Preparing the first start..." # the system checks new libraries when they are first loaded
        & (Join-Path (uv tool dir) "sprintsplit\Scripts\python.exe") -c "import sprintsplit.app.main, sprintsplit.pose.rtmpose, onnxruntime"
        Test-Exit

        $icon = Join-Path $env:LOCALAPPDATA "SprintSplit\SprintSplit.ico"
        New-Item -ItemType Directory -Force (Split-Path $icon) | Out-Null
        Copy-Item (Join-Path $source "src\sprintsplit\app\support\logo.ico") $icon
        $menu = [Environment]::GetFolderPath("Programs")
        $shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut("$menu\SprintSplit.lnk")
        $shortcut.TargetPath = Join-Path (uv tool dir --bin) "sprintsplit-gui.exe"
        $shortcut.IconLocation = $icon
        $shortcut.Save()
        Write-Host "Done. SprintSplit is in the start menu."
    }
    finally {
        Remove-Item -Recurse -Force $work
        Remove-Item Env:SETUPTOOLS_SCM_PRETEND_VERSION -ErrorAction SilentlyContinue
    }
}
