$ErrorActionPreference = "Stop"
if ($env:CAM2COORDS_BUILD_PYTHON) {
    & $env:CAM2COORDS_BUILD_PYTHON "$PSScriptRoot/build.py" @args
} else {
    & py -3.12 "$PSScriptRoot/build.py" @args
}
exit $LASTEXITCODE
