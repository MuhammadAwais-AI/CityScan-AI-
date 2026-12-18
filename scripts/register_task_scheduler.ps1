<#
.SYNOPSIS
    Registers CityScan AI in Windows Task Scheduler for 24/7 startup on boot/logon.
.DESCRIPTION
    Run in an elevated PowerShell session to register either the headless monitoring
    worker (run_monitor.py) or the full web server + monitor (run_server.py).
#>
param(
    [ValidateSet("server", "monitor")]
    [string]$Mode = "server",
    [string]$TaskName = "CityScanAI_24x7",
    [switch]$Unregister
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
    Write-Output "Unregistered scheduled task '$TaskName'."
    exit 0
}

if (-not (Test-Path $PythonExe)) {
    throw "Virtual environment python not found at $PythonExe"
}

$ScriptRel = if ($Mode -eq "server") { "scripts\run_server.py" } else { "scripts\run_monitor.py" }
$Action = New-ScheduledTaskAction `
    -Execute $PythonExe `
    -Argument $ScriptRel `
    -WorkingDirectory $ProjectRoot

$Trigger = New-ScheduledTaskTrigger -AtStartup
$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Days 0)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Description "CityScan AI autonomous 24/7 monitoring and verification service ($Mode)" `
    -Force | Out-Null

Write-Output "Registered Task Scheduler job '$TaskName' -> $PythonExe $ScriptRel (WorkingDirectory: $ProjectRoot)"
