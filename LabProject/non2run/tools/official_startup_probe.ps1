param([Parameter(Mandatory=$true)][string]$Report, [switch]$Launch)
$ErrorActionPreference = 'Stop'
$out = Join-Path $Report 'startup'
if (Test-Path -LiteralPath $out) { throw 'Existing startup evidence refused' }
if (-not (Test-Path -LiteralPath (Join-Path $Report 'preparation.json'))) { throw 'Preparation required' }
New-Item -ItemType Directory -Path $out | Out-Null
function Save($name, $value) {
    $path = Join-Path $out $name
    if (Test-Path -LiteralPath $path) { throw 'Existing evidence refused' }
    [IO.File]::WriteAllText($path, ($value | ConvertTo-Json -Depth 14), (New-Object Text.UTF8Encoding($false)))
}
$exe = 'C:/Program Files (x86)/Delsys, Inc/Trigno Discover/TrignoDiscover.exe'
$install = Split-Path -Parent $exe
$existing = @(Get-Process -Name TrignoDiscover -ErrorAction SilentlyContinue | Select-Object Id,SessionId,StartTime,Path,MainWindowTitle)
Add-Type -TypeDefinition @'
using System;
using System.Text;
using System.Runtime.InteropServices;
public static class StartupDesktop {
 [DllImport("user32.dll")] public static extern IntPtr GetProcessWindowStation();
 [DllImport("user32.dll")] public static extern IntPtr GetThreadDesktop(uint id);
 [DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();
 [DllImport("user32.dll", SetLastError=true)] public static extern bool GetUserObjectInformation(IntPtr h,int index,StringBuilder text,int length,out int needed);
 public static string Name(IntPtr h) { var s=new StringBuilder(512); int n; return GetUserObjectInformation(h,2,s,1024,out n) ? s.ToString() : "ERROR:"+Marshal.GetLastWin32Error(); }
}
'@
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
$runtime = @(& dotnet --list-runtimes 2>&1 | ForEach-Object { "$_" })
$runtimeExit = $LASTEXITCODE
$shortcuts = @()
$shell = New-Object -ComObject WScript.Shell
foreach ($menu in @('C:/ProgramData/Microsoft/Windows/Start Menu/Programs', (Join-Path $env:APPDATA 'Microsoft/Windows/Start Menu/Programs'))) {
    if (Test-Path -LiteralPath $menu) {
        foreach ($link in @(Get-ChildItem -LiteralPath $menu -Filter '*Trigno*.lnk' -Recurse -ErrorAction SilentlyContinue)) {
            $s=$shell.CreateShortcut($link.FullName)
            $shortcuts += [pscustomobject]@{path=$link.FullName;target=$s.TargetPath;arguments=$s.Arguments;working_directory=$s.WorkingDirectory}
        }
    }
}
$files=@()
foreach ($f in @(Get-ChildItem -LiteralPath $install -File | Where-Object { $_.Name -match '^(TrignoDiscover|Delsys\.|.*[Ll]icen[sc]|.*[Ll]og).*' })) {
    $signature=Get-AuthenticodeSignature -LiteralPath $f.FullName
    $files += [pscustomobject]@{path=$f.FullName;sha256=(Get-FileHash -LiteralPath $f.FullName -Algorithm SHA256).Hash.ToLowerInvariant();file_version=$f.VersionInfo.FileVersion;product_version=$f.VersionInfo.ProductVersion;signature_status="$($signature.Status)";signer_subject=$signature.SignerCertificate.Subject}
}
$envRecord=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');identity=$identity.Name;sid=$identity.User.Value;admin=$principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator);session_id=(Get-Process -Id $PID).SessionId;user_interactive=[Environment]::UserInteractive;session_name=$env:SESSIONNAME;cwd=(Get-Location).Path;process_window_station=[StartupDesktop]::Name([StartupDesktop]::GetProcessWindowStation());thread_desktop=[StartupDesktop]::Name([StartupDesktop]::GetThreadDesktop([StartupDesktop]::GetCurrentThreadId()));existing_processes=$existing;runtime_list=$runtime;runtime_exit=$runtimeExit;runtimeconfig=(Get-Content -LiteralPath (Join-Path $install 'TrignoDiscover.runtimeconfig.json') -Raw | ConvertFrom-Json);shortcuts=$shortcuts;files=$files;command_line=[Environment]::CommandLine}
Save 'environment.json' $envRecord
# Only known app-named directories, never a recursive user-profile scan.
$roots=@($install, (Join-Path $env:APPDATA 'Delsys'), (Join-Path $env:LOCALAPPDATA 'Delsys'), (Join-Path $env:PROGRAMDATA 'Delsys'), (Join-Path $env:APPDATA 'Trigno Discover'), (Join-Path $env:LOCALAPPDATA 'Trigno Discover'))
function LogInventory {
    $result=@()
    foreach ($r in $roots) {
        if (Test-Path -LiteralPath $r) {
            $result += [pscustomobject]@{root=$r;exists=$true;files=@(Get-ChildItem -LiteralPath $r -Recurse -File -ErrorAction SilentlyContinue | Where-Object {$_.Extension -in @('.log','.txt','.config','.xml','.json')} | Select-Object FullName,Length,LastWriteTimeUtc)}
        } else { $result += [pscustomobject]@{root=$r;exists=$false;files=@()} }
    }
    return $result
}
Save 'logs_before.json' @(LogInventory)
if (-not $Launch) { Write-Output 'Environment evidence saved; launch not requested.'; exit 0 }
if ($existing.Count -gt 0 -or (Get-Process -Name TrignoDiscover -ErrorAction SilentlyContinue)) { Save 'launch.json' @{launched=$false;reason='Existing user process; no takeover'}; exit 0 }
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$started=[DateTime]::UtcNow
$app=Start-Process -FilePath $exe -WorkingDirectory $install -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $out 'stdout.txt') -RedirectStandardError (Join-Path $out 'stderr.txt')
$retainedHandle=$app.Handle
$samples=@()
for ($i=0;$i -lt 12;$i++) {
    Start-Sleep -Seconds 2
    $app.Refresh()
    $controls=@()
    $uiErrors=@()
    if (-not $app.HasExited) {
        try {
            $condition=New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty,$app.Id)
            $windows=[System.Windows.Automation.AutomationElement]::RootElement.FindAll([System.Windows.Automation.TreeScope]::Children,$condition)
            foreach ($w in $windows) {
                foreach ($el in $w.FindAll([System.Windows.Automation.TreeScope]::Subtree,[System.Windows.Automation.Condition]::TrueCondition)) {
                    $c=$el.Current
                    $controls += [pscustomobject]@{name=$c.Name;automation_id=$c.AutomationId;control_type=$c.ControlType.ProgrammaticName;enabled=$c.IsEnabled;offscreen=$c.IsOffscreen}
                }
            }
        } catch { $uiErrors += $_.ToString() }
    }
    $samples += [pscustomobject]@{utc=[DateTime]::UtcNow.ToString('o');has_exited=$app.HasExited;controls=$controls;ui_errors=$uiErrors;responding=if($app.HasExited){$null}else{$app.Responding};main_window_title=if($app.HasExited){$null}else{$app.MainWindowTitle}}
    if ($app.HasExited) { break }
}
$app.Refresh()
$ended=[DateTime]::UtcNow
Save 'launch.json' ([ordered]@{launched=$true;executable=$exe;arguments=@();working_directory=$install;window_style='Hidden';pid=$app.Id;start_utc=$started.ToString('o');observation_end_utc=$ended.ToString('o');has_exited=$app.HasExited;exit_code=if($app.HasExited){$app.ExitCode}else{$null};exit_time_utc=if($app.HasExited){$app.ExitTime.ToUniversalTime().ToString('o')}else{$null};samples=$samples;remaining_processes=@(Get-Process -Name TrignoDiscover -ErrorAction SilentlyContinue | Select-Object Id,SessionId,StartTime,Path,MainWindowTitle);scope='No import, export, connection, acquisition or activation. No process terminated.'})
Start-Sleep -Seconds 3
$eventStart=$started.AddSeconds(-5)
$eventEnd=[DateTime]::UtcNow
$events=@();$queryErrors=@()
try {
    $events=@(Get-WinEvent -FilterHashtable @{LogName='Application';StartTime=$eventStart.ToLocalTime();EndTime=$eventEnd.ToLocalTime()} -ErrorAction Stop | ForEach-Object { [pscustomobject]@{time_utc=$_.TimeCreated.ToUniversalTime().ToString('o');id=$_.Id;provider=$_.ProviderName;record_id=$_.RecordId;message=$_.Message;xml=$_.ToXml()} })
} catch { $queryErrors += [pscustomobject]@{id=$_.FullyQualifiedErrorId;message=$_.ToString()} }
Save 'application_events.json' @{start_utc=$eventStart.ToString('o');end_utc=$eventEnd.ToString('o');query='Application; exact inclusive launch window; no keyword filter or maximum count';events=$events;errors=$queryErrors}
Save 'logs_after.json' @(LogInventory)
Write-Output 'PASS recorded official startup observation; evidence saved to research stage.'
