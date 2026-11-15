# Minimal Kaggle Kernels API client (no Python needed). Reads the token from
# %USERPROFILE%\.kaggle\kaggle.json ({"username","key"}) or KAGGLE_API_TOKEN.
#
#   powershell -File kaggle/kaggle_api.ps1 push   phase1   # upload + start kaggle/phase1/kernel.py
#   powershell -File kaggle/kaggle_api.ps1 status phase1
#   powershell -File kaggle/kaggle_api.ps1 output phase1   # download outputs to kaggle/phase1/output
param(
    [Parameter(Mandatory)] [ValidateSet("push", "status", "output", "whoami")] [string] $Action,
    [string] $Name
)
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Kaggle = $PSScriptRoot
$Base = "https://www.kaggle.com/api/v1"

$cred = Join-Path $env:USERPROFILE ".kaggle\kaggle.json"
if (Test-Path $cred) {
    $j = Get-Content $cred -Raw | ConvertFrom-Json
    $User = $j.username
    $Headers = @{ Authorization = "Basic " + [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes("$($j.username):$($j.key)")) }
} elseif ($env:KAGGLE_API_TOKEN -or (Test-Path (Join-Path $env:USERPROFILE ".kaggle\access_token"))) {
    # New-style KGAT_ token: file holds the token; username from KAGGLE_USERNAME
    # or a second file .kaggle\username.
    $tok = if ($env:KAGGLE_API_TOKEN) { $env:KAGGLE_API_TOKEN } else { (Get-Content (Join-Path $env:USERPROFILE ".kaggle\access_token") -Raw).Trim() }
    $uf = Join-Path $env:USERPROFILE ".kaggle\username"
    $User = if ($env:KAGGLE_USERNAME) { $env:KAGGLE_USERNAME } elseif (Test-Path $uf) { (Get-Content $uf -Raw).Trim() } else { throw "Set KAGGLE_USERNAME or write your Kaggle username to $uf" }
    $Headers = @{ Authorization = "Bearer $tok" }
} else {
    throw "No Kaggle token: create one at kaggle.com/settings (API -> Create New Token) and save it as $cred"
}

function Api($method, $path, $body = $null) {
    $p = @{ Method = $method; Uri = "$Base/$path"; Headers = $Headers; UseBasicParsing = $true }
    if ($body) { $p.Body = [Text.Encoding]::UTF8.GetBytes(($body | ConvertTo-Json -Depth 5)); $p.ContentType = "application/json" }
    Invoke-RestMethod @p
}

$slug = "kan-heart-$Name"
switch ($Action) {
    "whoami" { Write-Output "user: $User"; Api GET "kernels/list?user=$User&pageSize=5" | Select-Object ref, lastRunTime | Format-Table }
    "push" {
        $dir = Join-Path $Kaggle $Name
        $meta = Get-Content (Join-Path $dir "kernel-metadata.json") -Raw | ConvertFrom-Json
        $body = [ordered]@{
            slug = "$User/$slug"; newTitle = $slug; text = (Get-Content (Join-Path $dir "kernel.py") -Raw)
            language = "python"; kernelType = "script"; isPrivate = $true
            enableGpu = [bool]$meta.enable_gpu; enableTpu = $false; enableInternet = $true
            datasetDataSources = @(); competitionDataSources = @(); kernelDataSources = @(); modelDataSources = @(); categoryIds = @()
        }
        if ($meta.enable_gpu) { $body.machineShape = "NvidiaTeslaT4" }
        $r = Api POST "kernels/push" $body
        $r | Format-List
        if ($r.error) { exit 1 }
    }
    "status" { Api GET "kernels/status?userName=$User&kernelSlug=$slug" | Format-List }
    "output" {
        $out = Join-Path $Kaggle "$Name\output"
        New-Item -ItemType Directory -Force $out | Out-Null
        $r = Api GET "kernels/output?userName=$User&kernelSlug=$slug"
        if ($r.log) { [IO.File]::WriteAllText((Join-Path $out "kernel_log.json"), $r.log) }
        foreach ($f in $r.files) {
            $dest = Join-Path $out ($f.fileName -replace '/', '\')
            New-Item -ItemType Directory -Force (Split-Path $dest) | Out-Null
            Invoke-WebRequest -Uri $f.url -OutFile $dest -UseBasicParsing
            Write-Output "downloaded $($f.fileName)"
        }
    }
}
