# Building and releasing Cam2Coords

## Purpose

Build native Windows and Linux x64 distributions and publish them from a version tag. The standalone launcher uses the same Gradio interface and DA3 implementation as the source app. Gradio supplies its built frontend and serves it from the same port. The repository has no frontend build step.

## Contents

1. [Build locally](#build-locally)
2. [Test a workflow run](#test-a-workflow-run)
3. [Tag a release](#tag-a-release)
4. [Diagnose a build or release failure](#diagnose-a-build-or-release-failure)
5. [Related documents](#related-documents)

## Build locally

Use native x86-64 Windows for the Windows package. For the Linux package, use an Ubuntu 22.04 x86-64 environment, including a WSL 2 distribution, with Python 3.12, Git and binutils. Official builds use Python 3.12.16 on Ubuntu and 3.12.10 on Windows, as provided by the Actions Python version manifest. A build on a newer Linux environment may introduce a newer glibc requirement.

If Python 3.12 is unavailable in your WSL distribution, an installed `uv` can provide it. Run `uv python install 3.12.16`, then `export CAM2COORDS_BUILD_PYTHON="$(uv python find 3.12.16)"` before running the Linux wrapper. Use the same Python for the archive command.

The build script recreates `build/`, `dist/` and `.venv-build/` in the checkout. Copy any results you want to retain before rebuilding. The CPU variant downloads several hundred megabytes during a fresh build. Budget several gigabytes of download and free disk space for CUDA. CUDA hardware is optional for the build.

Linux or WSL 2:

```bash
sudo apt-get update
sudo apt-get install git binutils libglib2.0-0 libgomp1
./scripts/build_linux.sh --variant cpu
./dist/Cam2Coords/Cam2Coords --version
./dist/Cam2Coords/Cam2Coords --selftest --device cpu --no-browser
python3.12 scripts/archive_release.py --platform linux --variant cpu --version dev
```

Windows PowerShell:

```powershell
.\scripts\build_windows.ps1 --variant cpu
.\dist\Cam2Coords\Cam2Coords.exe --version
.\dist\Cam2Coords\Cam2Coords.exe --selftest --device cpu --no-browser
py -3.12 scripts/archive_release.py --platform windows --variant cpu --version dev
```

Use `--variant cuda` to install the pinned CUDA 12.6 wheels. Pass `--version vX.Y.Z` to both scripts for a local versioned build. The build defaults to a visible console. On Windows, pass `--windowed` for a separate GUI build after testing the console build. A CPU-only single-file build is possible with a different PyInstaller spec if the startup extraction cost is acceptable. The supported release format keeps the executable and dependencies in one directory.

## Test a workflow run

GitHub requires the workflow to exist on the default branch before it accepts manual dispatch. Once it is available, run the build-only workflow on the ref you want to test. The ref must exist on GitHub.

```bash
gh workflow run release.yml --ref packaging/pyinstaller
gh run list --workflow release.yml --limit 5
gh run watch RUN_ID --exit-status
gh run download RUN_ID --dir release-test
```

Replace `RUN_ID` with the numeric ID from `gh run list`. A manual run uploads archives or numbered parts and SHA256 files as workflow artifacts.

## Tag a release

1. Switch to the branch containing the commit to release. Confirm the workflow and executable smoke tests pass.
2. Choose the next version and tag the release commit. The tag sets the artifact names, `--version` output and Windows file version metadata. The desktop launcher reads a generated version file, so there is no separate version constant to edit.

   ```bash
   git tag -a vX.Y.Z -m "Cam2Coords vX.Y.Z"
   git push origin vX.Y.Z
   ```

3. Check the workflow and release assets after the build matrix passes.

   ```bash
   gh run list --workflow release.yml --limit 5
   gh release view vX.Y.Z
   ```

Tags with `-rc`, `-beta`, or `-alpha` are marked as pre-releases. The workflow checks uploaded files against their SHA256 hashes before publishing. Archives above 1,900 MiB are published as numbered parts with assembly instructions in the release notes.

If you update the pinned checkpoint revision, update the two official file hashes in [desktop_models.py](desktop_models.py) as part of that change.

## Diagnose a build or release failure

| Symptom | Check |
| --- | --- |
| Failure during analysis | Rebuild with `--log-level DEBUG` and inspect `build/pyinstaller/cam2coords/warn-cam2coords.txt`. Many warnings concern optional modules. Use the executable traceback to identify the missing runtime dependency. |
| UI opens without assets or DA3 fails to import | Run the executable with `--selftest --device cpu --no-browser`. Review Gradio asset paths, DA3 YAML files, and dynamic imports in the [PyInstaller spec](packaging/cam2coords.spec). |
| Self-test passes but a real photo fails | Check checkpoint availability, RAM, resolved device, and the console output. The self-test exercises native dependencies and synthetic depth offline. |
| Release upload fails | Check tag format, repository Actions permissions, and available artifact storage. Verify the workflow produced all four archives or their parts. |

## Related documents

- [Standalone installation and use](README.md#standalone-executables)
- [Model contract and verification](docs/model_notes.md)
- [Docker deployment](DOCKER.md)
