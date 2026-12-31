## Standalone downloads

Choose the archive for your OS and processor. Use CPU for any supported machine or CUDA for a compatible NVIDIA GPU. Extract the entire archive and start `Cam2Coords.exe` on Windows or `./Cam2Coords` on Linux. The first photo in real mode downloads the DA3 checkpoint (1.24 GiB).

Verify your downloads against `SHA256SUMS.txt`. If an archive has numbered parts, download and verify all its parts before joining them.

Linux (replace the version and variant with the ones downloaded):

```bash
archive=cam2coords-vX.Y.Z-linux-x64-cuda.tar.gz
cat "$archive".part[0-9][0-9][0-9] > "$archive"
tar -xzf "$archive"
```

Windows PowerShell (replace the version and variant with the ones downloaded):

```powershell
$archive = 'cam2coords-vX.Y.Z-windows-x64-cuda.zip'
$parts = @(Get-ChildItem -File "$archive.part*" | Sort-Object Name)
if ($parts.Count -eq 0) { throw 'No archive parts found.' }
$output = [IO.File]::Create((Join-Path (Get-Location) $archive))
try {
    foreach ($part in $parts) {
        $inputFile = $part.OpenRead()
        try { $inputFile.CopyTo($output) } finally { $inputFile.Dispose() }
    }
} finally { $output.Dispose() }
tar.exe -xf $archive
if ($LASTEXITCODE -ne 0) { throw 'Could not extract the joined ZIP archive.' }
```
