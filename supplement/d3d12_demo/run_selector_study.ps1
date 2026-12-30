param(
    [Parameter(Mandatory=$true)][string]$OutputRoot,
    [ValidateRange(1,10)][int]$Runs = 3,
    [switch]$Braids
)
$ErrorActionPreference = 'Stop'
$scriptRoot = $PSScriptRoot
$workspace = [System.IO.Path]::GetFullPath((Join-Path $scriptRoot '../../..'))
$OutputRoot = [System.IO.Path]::GetFullPath($OutputRoot)
if (Test-Path -LiteralPath $OutputRoot) { throw 'Use a fresh output directory.' }
New-Item -ItemType Directory -Path $OutputRoot | Out-Null
$deps = Join-Path $workspace 'target/selector-tools'
New-Item -ItemType Directory -Force -Path $deps | Out-Null
$headers = Join-Path $deps 'Vulkan-Headers'
if (!(Test-Path -LiteralPath $headers)) {
    git clone --depth=1 --branch v1.3.290 https://github.com/KhronosGroup/Vulkan-Headers.git $headers
    if ($LASTEXITCODE -ne 0) { throw 'Header download failed.' }
}
if ((git -C $headers rev-parse HEAD) -ne 'b379292b2ab6df5771ba9870d53cf8b2c9295daf') {
    throw 'Unexpected Vulkan-Headers version.'
}
$dxcRoot = Join-Path $deps 'dxc-1.8.2505.1'
if (!(Test-Path -LiteralPath "$dxcRoot/bin/x64/dxc.exe")) {
    $zip = Join-Path $deps 'dxc-1.8.2505.1.zip'
    Invoke-WebRequest 'https://github.com/microsoft/DirectXShaderCompiler/releases/download/v1.8.2505.1/dxc_2025_07_14.zip' -OutFile $zip
    if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne '9AD895A6B039E3A8F8C22A1009F866800B840A74B50DB9218D13319E215EA8A4') {
        throw 'DXC archive checksum mismatch.'
    }
    Expand-Archive -LiteralPath $zip -DestinationPath $dxcRoot -Force
}
$vc = Get-ChildItem 'C:/Program Files*/Microsoft Visual Studio/2022/*/VC/Auxiliary/Build/vcvars64.bat' |
    Select-Object -First 1 -ExpandProperty FullName
if (!$vc) { throw 'Visual Studio 2022 x64 C++ tools are required.' }
$sdk = Get-ChildItem 'C:/Program Files (x86)/Windows Kits/10/bin/*/x64/dxc.exe' |
    Sort-Object FullName -Descending |
    Select-Object -First 1 -ExpandProperty DirectoryName
if (!$sdk) { throw 'Windows SDK with DXC is required.' }
$oldPath, $oldCapture, $oldCompare = $env:PATH, $env:CESAA_CAPTURE, $env:CESAA_COMPARE
$roots = @()
$oldBraids = $env:CESAA_BRAIDS
if ($Braids) { $Runs = 1 }
try {
    $env:PATH = "$sdk;$oldPath"
    $env:CESAA_COMPARE = '1'
    $env:CESAA_BRAIDS = if ($Braids) { '1' } else { $null }
    for ($run=1; $run -le $Runs; $run++) {
        $capture = Join-Path $OutputRoot "run$run"
        $roots += $capture
        $env:CESAA_CAPTURE = $capture
        $build = Join-Path $OutputRoot "build$run"
        & "$scriptRoot/build.bat" $build 2>&1 | Tee-Object "$OutputRoot/d3d12-$run.log"
        if ($LASTEXITCODE -ne 0) { throw "D3D12 run $run failed." }
        $command = 'call "{0}" >nul && "{1}" "{2}" "{3}" "{4}"' -f $vc, "$scriptRoot/build_vk.bat", $capture, "$headers/include", "$dxcRoot/bin/x64/dxc.exe"
        cmd.exe /d /c $command 2>&1 | Tee-Object "$OutputRoot/vulkan-$run.log"
        if ($LASTEXITCODE -ne 0) { throw "Vulkan run $run failed." }
    }
    if ($Braids) {
        python -B "$scriptRoot/../scripts/braid_study.py" $capture "$OutputRoot/results"
    } else {
        python -B "$scriptRoot/../scripts/compare_study.py" "$OutputRoot/results" @roots
    }
    if ($LASTEXITCODE -ne 0) { throw 'Analysis failed.' }
} finally {
    $env:CESAA_BRAIDS = $oldBraids
    $env:PATH, $env:CESAA_CAPTURE, $env:CESAA_COMPARE = $oldPath, $oldCapture, $oldCompare
}
