# Registers (or removes) the hourly "PitGenius auto" task in Windows Task Scheduler.
#
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_windows.ps1              # register
#   powershell -ExecutionPolicy Bypass -File scripts\schedule_windows.ps1 -Unregister  # remove
#
# The task runs `python -m pitgenius auto` every hour while you are logged in, and catches up
# after the computer was asleep or off. Idle runs make one OpenF1 call and exit.
# Output goes to logs\auto.log. Check it with: Get-ScheduledTaskInfo -TaskName "PitGenius auto"
param([switch]$Unregister, [string]$TaskName = "PitGenius auto")

$ErrorActionPreference = "Stop"
$project = Split-Path -Parent $PSScriptRoot

if ($Unregister) {
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Output "Removed task '$TaskName'."
    return
}

$python = (Get-Command python).Source
$action = New-ScheduledTaskAction -Execute $python -Argument "-m pitgenius auto" -WorkingDirectory $project
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).Date.AddHours((Get-Date).Hour + 1) `
    -RepetitionInterval (New-TimeSpan -Hours 1) -RepetitionDuration (New-TimeSpan -Days 3650)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -DontStopIfGoingOnBatteries -AllowStartIfOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "PitGenius race-weekend automation: python -m pitgenius auto (see logs\auto.log)" -Force | Out-Null
Write-Output "Registered '$TaskName': $python -m pitgenius auto, hourly, in $project"
