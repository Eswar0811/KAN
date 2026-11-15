# Builds kaggle/<Name>/cell.txt: ONE line of Python for a Kaggle notebook cell
# (typed in through the browser). It carries a base64 tar.gz of: the listed repo
# files (overlay), overlay_runner.py, cmds.txt and pip.txt.
#
#   powershell -File kaggle/build_cell.ps1 -Name phase1 -Files src/solvers/aliev_panfilov_surface.py,... `
#       -Commands "python tests/test_surface_solver.py" -Pip meshio,scikit-fem
param(
    [Parameter(Mandatory)] [string] $Name,
    [Parameter(Mandatory)] [string[]] $Files,
    [Parameter(Mandatory)] [string[]] $Commands,
    [string[]] $Pip = @()
)
$ErrorActionPreference = "Stop"
$Kaggle = $PSScriptRoot
$Repo = Split-Path $Kaggle -Parent
$stage = Join-Path $env:TEMP "kan_cell_$Name"
Remove-Item $stage -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force "$stage\files" | Out-Null
$utf8 = New-Object Text.UTF8Encoding $false
foreach ($f in $Files) {
    $dest = Join-Path "$stage\files" $f
    New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
    # normalise to LF so the archive is smaller and Python sees Unix text
    [IO.File]::WriteAllText($dest, ([IO.File]::ReadAllText((Join-Path $Repo $f)) -replace "`r`n", "`n"), $utf8)
}
[IO.File]::WriteAllText("$stage\run.py", ([IO.File]::ReadAllText("$Kaggle\overlay_runner.py") -replace "`r`n", "`n"), $utf8)
[IO.File]::WriteAllText("$stage\cmds.txt", ($Commands -join "`n"), $utf8)
[IO.File]::WriteAllText("$stage\pip.txt", ($Pip -join " "), $utf8)

$tgz = Join-Path $env:TEMP "kan_cell_$Name.tgz"
& tar.exe -czf $tgz -C $stage files run.py cmds.txt pip.txt
if ($LASTEXITCODE) { throw "tar failed" }
$b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes($tgz))
# gzip.decompress verifies the CRC32, so a mistyped character fails loudly
# instead of tarfile silently extracting a corrupted file.
$line = "import base64,io,tarfile,shutil,gzip;shutil.rmtree('/tmp/ov',True);tarfile.open(fileobj=io.BytesIO(gzip.decompress(base64.b64decode('$b64')))).extractall('/tmp/ov',filter='data');exec(open('/tmp/ov/run.py').read())"
New-Item -ItemType Directory -Force (Join-Path $Kaggle $Name) | Out-Null
[IO.File]::WriteAllText((Join-Path $Kaggle "$Name\cell.txt"), $line, $utf8)
Write-Output "cell: $($line.Length) chars, $($Files.Count) files"
