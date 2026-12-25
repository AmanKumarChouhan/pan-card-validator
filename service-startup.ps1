param([switch]$Disable, [ValidateSet("cpu","gpu")][string]$Device = "gpu")
$ErrorActionPreference = "Stop"
$startup = [Environment]::GetFolderPath("Startup")
$path = Join-Path $startup "PAN Validator Research.lnk"
$exe = Join-Path $PSScriptRoot ".venv-gpu\Scripts\pythonw.exe"
$shell = New-Object -ComObject WScript.Shell
$link = $shell.CreateShortcut($path)
if (Test-Path -LiteralPath $path) {
    if ($link.TargetPath -ne $exe -or $link.WorkingDirectory -ne $PSScriptRoot -or
        $link.Arguments -notin @("-m pan_validator.service serve --device gpu", "-m pan_validator.service serve --device cpu")) {
        throw "A different shortcut already uses this name."
    }
}
if ($Disable) {
    if (Test-Path -LiteralPath $path) {
        Remove-Item -LiteralPath $path
    }
    Write-Output "Sign-in startup disabled. Running services are unchanged."
    return
}
if (!(Test-Path -LiteralPath $exe -PathType Leaf)) { throw "Missing project environment." }
$link.TargetPath = $exe
$link.WorkingDirectory = $PSScriptRoot
$link.Arguments = "-m pan_validator.service serve --device $Device"
$link.Description = "Keep YuNet and Intel retail ready for local synthetic batch validation."
$link.Save()
$saved = $shell.CreateShortcut($path)
$saved | Select-Object FullName,TargetPath,WorkingDirectory,Arguments | Format-List
