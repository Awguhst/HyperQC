<#
.SYNOPSIS
    CPU load of the Windows host outside the WSL2 virtual machine, sampled for the
    benchmark gate of benchmarks/run_suite.py (--host-load).

.DESCRIPTION
    A case that runs inside WSL2 cannot see the programs of the Windows host: they take
    processor time from the virtual machine without appearing in it.  This script measures
    them on the host.  Every -IntervalSeconds it appends one line to -Out:

        <unix time> <interval in s> <percent> <process>:<percent of one CPU>,...

    <percent> is the CPU time that all Windows processes except the WSL2 virtual machine
    (vmmem, vmmemWSL) and the idle process used during the interval, as a percentage of all
    logical processors.  The busiest processes follow.  The values come from the "Process"
    performance counters, which cover every process, also the protected ones (the virus
    scanner, the desktop compositor, services) whose CPU time Get-Process cannot read.

    run_suite.py --host-load <file> waits before each case until the host has been quiet and
    repeats a case during which it was not (docs/benchmarking.md).

    -KeepAwake also asks Windows not to go to sleep on idle while the computer is on mains
    power: the per-process request a video player makes.  No power setting is changed, the
    request ends with this script, and closing the lid or choosing Sleep still work.

    The script stops after -Hours, or as soon as the file "<Out>.stop" exists.

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\host_load.ps1 -Out C:\temp\host_load.txt -KeepAwake

    and in WSL2:  python benchmarks/run_suite.py --suite cc --host-load /mnt/c/temp/host_load.txt
#>
param(
    [Parameter(Mandatory = $true)][string]$Out,
    [int]$IntervalSeconds = 30,
    [double]$Hours = 24,
    [switch]$KeepAwake
)

$inv = [System.Globalization.CultureInfo]::InvariantCulture
$ncpu = [Environment]::ProcessorCount
$stop = "$Out.stop"
$end = (Get-Date).AddHours($Hours)
$ES_CONTINUOUS = [uint32]2147483648
$ES_SYSTEM_REQUIRED = [uint32]1
if ($KeepAwake) {
    Add-Type -Namespace HyperQC -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
    Add-Type -AssemblyName System.Windows.Forms
}

Add-Content -Path $Out -Encoding Ascii -Value ([string]::Format($inv,
    '# host_load.ps1 started {0:yyyy-MM-dd HH:mm:ss zzz}; {1} logical processors; one sample per {2} s; keep-awake {3}',
    (Get-Date), $ncpu, $IntervalSeconds, [bool]$KeepAwake))
try {
    while ((Get-Date) -lt $end -and -not (Test-Path $stop)) {
        if ($KeepAwake) {
            $flags = $ES_CONTINUOUS            # on battery: sleep as usual
            if ([System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus -eq 'Online') {
                $flags = $ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED
            }
            [void][HyperQC.Power]::SetThreadExecutionState($flags)
        }
        try {
            # A process that exits during the interval makes Get-Counter report one invalid
            # sample; the others are still returned.
            $set = Get-Counter '\Process(*)\% Processor Time' -SampleInterval $IntervalSeconds `
                               -MaxSamples 1 -ErrorAction SilentlyContinue
        } catch {
            $set = $null
        }
        if ($null -eq $set) { Start-Sleep -Seconds 5; continue }
        $byName = @{}
        $total = 0.0
        foreach ($s in $set.CounterSamples) {
            if ($s.Status -gt 1) { continue }   # 0 valid data, 1 new data
            $name = $s.InstanceName
            if ($name -eq '_total' -or $name -eq 'idle' -or $name -like 'vmmem*') { continue }
            $name = ($name -replace '#\d+$', '') -replace '\s', '_'
            $total += $s.CookedValue
            if ($byName.ContainsKey($name)) { $byName[$name] += $s.CookedValue }
            else { $byName[$name] = $s.CookedValue }
        }
        $top = ($byName.GetEnumerator() | Sort-Object Value -Descending | Select-Object -First 4 |
                ForEach-Object { [string]::Format($inv, '{0}:{1:F1}', $_.Key, $_.Value) }) -join ','
        $stamp = ([DateTimeOffset]$set.Timestamp).ToUnixTimeSeconds()
        Add-Content -Path $Out -Encoding Ascii -Value ([string]::Format($inv, '{0} {1} {2:F2} {3}',
            $stamp, $IntervalSeconds, $total / $ncpu, $top))
    }
} finally {
    if ($KeepAwake) { [void][HyperQC.Power]::SetThreadExecutionState($ES_CONTINUOUS) }
}
