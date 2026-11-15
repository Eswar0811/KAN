# Builds kaggle/<Name>/kernel.py + kernel-metadata.json from kernel_template.py.
# Overlay = every file under the repo (excluding data/, results/, kaggle/) that
# is new or differs from the pristine GitHub main snapshot (.pristine_main.zip).
#
#   powershell -File kaggle/build_kernel.ps1 -Name phase1 -Commands "python tests/test_surface_solver.py","python scripts/run_la_surface.py" -Pip meshio,scikit-fem
param(
    [Parameter(Mandatory)] [string] $Name,
    [Parameter(Mandatory)] [string[]] $Commands,
    [string[]] $Pip = @(),
    [switch] $Gpu,
    [string] $User = $env:KAGGLE_USERNAME
)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.IO.Compression.FileSystem
$Kaggle = $PSScriptRoot
$Repo = Split-Path $Kaggle -Parent

$pristine = @{}
$zip = [IO.Compression.ZipFile]::OpenRead((Join-Path $Kaggle ".pristine_main.zip"))
$sha = [Security.Cryptography.SHA256]::Create()
foreach ($e in $zip.Entries) {
    if ($e.FullName.EndsWith("/")) { continue }
    $rel = $e.FullName.Substring($e.FullName.IndexOf("/") + 1)
    $s = $e.Open(); $pristine[$rel] = [BitConverter]::ToString($sha.ComputeHash($s)); $s.Close()
}
$zip.Dispose()

function PyStr([string] $s) { '"' + $s.Replace('\', '\\').Replace('"', '\"') + '"' }

$overlay = @()
Get-ChildItem $Repo -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($Repo.Length + 1).Replace('\', '/')
    if ($rel -match '^(data|results|kaggle)/' -or $rel -match '__pycache__') { return }
    $bytes = [IO.File]::ReadAllBytes($_.FullName)
    $h = [BitConverter]::ToString($sha.ComputeHash($bytes))
    if ($pristine[$rel] -ne $h) { $overlay += "    $(PyStr $rel): $(PyStr ([Convert]::ToBase64String($bytes)))," }
}

$py = (Get-Content (Join-Path $Kaggle "kernel_template.py") -Raw)
$py = $py.Replace("__OVERLAY__", "{`n" + ($overlay -join "`n") + "`n}")
$py = $py.Replace("__COMMANDS__", "[" + (($Commands | ForEach-Object { PyStr $_ }) -join ", ") + "]")
$py = $py.Replace("__PIP__", "[" + (($Pip | ForEach-Object { PyStr $_ }) -join ", ") + "]")

$out = Join-Path $Kaggle $Name
New-Item -ItemType Directory -Force $out | Out-Null
[IO.File]::WriteAllText((Join-Path $out "kernel.py"), $py, (New-Object Text.UTF8Encoding $false))
$meta = [ordered]@{
    id = "$User/kan-heart-$Name"; title = "kan-heart-$Name"; code_file = "kernel.py"; language = "python"
    kernel_type = "script"; is_private = $true; enable_gpu = [bool]$Gpu; enable_internet = $true
    dataset_sources = @(); competition_sources = @(); kernel_sources = @()
}
[IO.File]::WriteAllText((Join-Path $out "kernel-metadata.json"), ($meta | ConvertTo-Json), (New-Object Text.UTF8Encoding $false))
Write-Output "built $out\kernel.py with $($overlay.Count) overlaid files, gpu=$([bool]$Gpu)"
