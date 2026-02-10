# window_build.ps1 - Updated for Python 3.12.5

# Global variable to track if we need shell restart
$global:NeedsShellRestart = $false

function CheckLastExitCode {
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Command failed with exit code $LASTEXITCODE" -ForegroundColor White -BackgroundColor Red
        if ($Error.Count -gt 0) {
            Write-Host "Last error: $($Error[0])" -ForegroundColor Red
        }
        exit 1
    }
}

function Remove-Directory {
    param([string]$path)
    if (Test-Path -Path $path) {
        Write-Host "Removing directory: $path" -ForegroundColor Yellow
        try {
            # Try to take ownership and grant full control
            $acl = Get-Acl $path
            $acl.SetOwner([System.Security.Principal.NTAccount]$env:USERNAME)
            Set-Acl -Path $path -AclObject $acl

            $rule = New-Object System.Security.AccessControl.FileSystemAccessRule(
                $env:USERNAME, "FullControl", "ContainerInherit,ObjectInherit", "None", "Allow"
            )
            $acl.SetAccessRule($rule)
            Set-Acl -Path $path -AclObject $acl

            Remove-Item -Path $path -Recurse -Force -ErrorAction Stop
        }
        catch {
            Write-Host "Failed to remove $path : $_" -ForegroundColor Red
            exit 1
        }
    }
}

function InstallPython {
    $cwd = (Get-Location).Path
    $logFile = Join-Path $cwd "setup.log"

    # Check if pyenv is installed
    $pyenvVersion = & pyenv --version 2>$null
    if ($null -eq $pyenvVersion) {
        Write-Host "Pyenv-win not found. Installing..." -ForegroundColor Yellow
        
        Remove-Directory "$cwd\.pyenv"
        
        $installScript = "./install-pyenv-win.ps1"
        Invoke-WebRequest -UseBasicParsing `
            -Uri "https://raw.githubusercontent.com/pyenv-win/pyenv-win/master/pyenv-win/install-pyenv-win.ps1" `
            -OutFile $installScript
        
        & $installScript
        Remove-Item $installScript -Force -ErrorAction SilentlyContinue

        $global:NeedsShellRestart = $true
        Write-Host "`nPyenv-win installation complete." -ForegroundColor Green
        Write-Host "!!! PLEASE CLOSE THIS POWERSHELL WINDOW AND OPEN A NEW ONE !!!" -ForegroundColor Cyan -BackgroundColor Black
        Write-Host "Then re-run the script.`n"
        exit 0
    }

    Write-Host "Pyenv is installed. Checking/Installing Python 3.12.5..." -ForegroundColor Yellow

    # Install Python 3.12.5 if missing
    $installed = & pyenv versions --bare | Where-Object { $_ -eq "3.12.5" }
    if ($null -eq $installed) {
        Write-Host "Installing Python 3.12.5 (this may take 5–20 minutes)..." -ForegroundColor Yellow
        & pyenv install 3.12.5 *> $logFile
        
        # Verify installation
        $installedNow = & pyenv versions --bare | Where-Object { $_ -eq "3.12.5" }
        if ($null -eq $installedNow) {
            Write-Host "Python 3.12.5 installation appears to have failed." -ForegroundColor Red
            Write-Host "Check $logFile for details." -ForegroundColor Red
            exit 1
        }
    } else {
        Write-Host "Python 3.12.5 is already installed." -ForegroundColor Green
    }

    # Set global version
    Write-Host "Setting global Python version to 3.12.5..." -ForegroundColor Yellow
    & pyenv global 3.12.5

    # Upgrade pip
    Write-Host "Upgrading pip..." -ForegroundColor Yellow
    & python -m pip install --upgrade pip *> $logFile

    $global:NeedsShellRestart = $true
    Write-Host "`nPython 3.12.5 has been configured." -ForegroundColor Green
    Write-Host "!!! IMPORTANT: CLOSE THIS POWERSHELL WINDOW AND OPEN A NEW ONE !!!" -ForegroundColor Cyan -BackgroundColor Black
    Write-Host "Then re-run this script to continue the build.`n"
    exit 0
}

function CheckPython {
    param([int]$Attempt = 1)

    $pythonOutput = & python --version 2>$null
    $version = if ($pythonOutput) { $pythonOutput -replace "Python ", "" } else { "not found" }

    if ($version -match "^3\.12\.\d+$") {
        Write-Host "Good: Python $version is available" -ForegroundColor Green
        return $true
    }

    Write-Host "Current Python: $pythonOutput" -ForegroundColor Yellow

    if ($Attempt -eq 1) {
        Write-Host "Python 3.12.x not detected → starting installation..." -ForegroundColor Yellow
        InstallPython
        # InstallPython will exit with message to restart shell
    } else {
        Write-Host "Python 3.12.x still not available after install attempt." -ForegroundColor Red
        Write-Host "Try running these commands manually in a fresh shell:" -ForegroundColor Red
        Write-Host "  pyenv versions" -ForegroundColor White
        Write-Host "  pyenv global 3.12.5" -ForegroundColor White
        Write-Host "  python --version" -ForegroundColor White
        exit 1
    }
}

# ────────────────────────────────────────────────
# Main execution starts here
# ────────────────────────────────────────────────

Write-Host "Starting Windows build process..." -ForegroundColor Green

# Step 1: Ensure correct Python version
CheckPython -Attempt 1
# If we get here after restart, run second check
CheckPython -Attempt 2

# If we still needed restart but somehow continued — warn again
if ($global:NeedsShellRestart) {
    Write-Host "Warning: pyenv changes were made — shell restart is strongly recommended" -ForegroundColor Magenta
}

# Step 2: Install uv if needed
Write-Host "Installing/ensuring uv..." -ForegroundColor Yellow
& python -m pip install uv

# Step 3: Sync dependencies
Write-Host "Running uv sync..." -ForegroundColor Yellow
uv sync --no-dev --no-install-project --frozen
CheckLastExitCode

# Step 4: Add pyinstaller
Write-Host "Adding pyinstaller..." -ForegroundColor Yellow
uv add pyinstaller
CheckLastExitCode

# Step 5: Prepare build
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
Set-Location $scriptDir

$distDir = Join-Path $scriptDir "dist"
Remove-Directory $distDir

$buildScript = Join-Path $scriptDir "build_exe.py"
if (-not (Test-Path $buildScript)) {
    Write-Host "Build script not found: $buildScript" -ForegroundColor Red
    exit 1
}

# Step 6: Run the actual build
Write-Host "Running build_exe.py..." -ForegroundColor Yellow
uv run $buildScript
CheckLastExitCode

# Step 7: Copy deployment files
$deploymentDirName = "windows_deployment"
$distDeployment = Join-Path $distDir $deploymentDirName

if (-not (Test-Path $distDeployment)) {
    New-Item -ItemType Directory -Path $distDeployment | Out-Null
}

$sourceDeployment = Join-Path $scriptDir $deploymentDirName
if (-not (Test-Path $sourceDeployment)) {
    Write-Host "Source directory not found: $sourceDeployment" -ForegroundColor Red
    exit 1
}

Write-Host "Copying $deploymentDirName files to dist..." -ForegroundColor Yellow
Copy-Item -Path "$sourceDeployment\*" -Destination $distDeployment -Recurse -Force
CheckLastExitCode

Write-Host "`nBuild completed successfully!" -ForegroundColor Green
Write-Host "Output should be in: $distDir" -ForegroundColor Green