param([Parameter(Mandatory=$true)][string]$Report,
      [Parameter(Mandatory=$true)][string]$Step,
      [ValidateSet('Inspect','Select','Invoke','SetValue','Expand','Close')][string]$Action='Inspect',
      [string]$Name='', [string]$AutomationId='', [string]$Value='')
$ErrorActionPreference='Stop'
if ($Step -notmatch '^[a-z0-9_]+$') { throw 'Invalid step' }
$out=Join-Path $Report ('ui_'+$Step)
if (Test-Path -LiteralPath $out) { throw 'Existing evidence refused' }
New-Item -Path $out -ItemType Directory | Out-Null
$launch=Get-Content -LiteralPath (Join-Path $Report 'startup/launch.json') -Raw | ConvertFrom-Json
if (-not $launch.launched) { throw 'No owned launch' }
$app=Get-Process -Id $launch.pid -ErrorAction Stop
if ([IO.Path]::GetFullPath($app.Path) -ne [IO.Path]::GetFullPath($launch.executable) -or [Math]::Abs(($app.StartTime.ToUniversalTime()-[DateTime]::Parse($launch.start_utc).ToUniversalTime()).TotalSeconds) -gt 10) { throw 'Process identity mismatch' }
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
Add-Type -TypeDefinition 'using System.Runtime.InteropServices; public static class UiDpi { [DllImport("user32.dll")] public static extern bool SetProcessDPIAware(); }'
$dpiAware=[UiDpi]::SetProcessDPIAware()
$condition=New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty,$app.Id)
function Elements {
    $items=@()
    $windows=[System.Windows.Automation.AutomationElement]::RootElement.FindAll([System.Windows.Automation.TreeScope]::Children,$condition)
    foreach ($w in $windows) { foreach ($el in $w.FindAll([System.Windows.Automation.TreeScope]::Subtree,[System.Windows.Automation.Condition]::TrueCondition)) { $items += $el } }
    return $items
}
function Save($name,$data) { [IO.File]::WriteAllText((Join-Path $out $name),($data | ConvertTo-Json -Depth 10),(New-Object Text.UTF8Encoding($false))) }
$before=@(Elements)
$operation=[ordered]@{utc=[DateTime]::UtcNow.ToString('o');pid=$app.Id;action=$Action;name=$Name;automation_id=$AutomationId;value=$Value;command_line=[Environment]::CommandLine}
Save 'operation.json' $operation
if ($Action -ne 'Inspect') {
    $patternName=switch($Action){'Invoke'{'InvokePatternIdentifiers.Pattern'}'Select'{'SelectionItemPatternIdentifiers.Pattern'}'SetValue'{'ValuePatternIdentifiers.Pattern'}'Expand'{'ExpandCollapsePatternIdentifiers.Pattern'}'Close'{'WindowPatternIdentifiers.Pattern'}}
    $matches=@($before | Where-Object { ($Name -eq '' -or $_.Current.Name -eq $Name) -and ($AutomationId -eq '' -or $_.Current.AutomationId -eq $AutomationId) -and $_.Current.IsEnabled -and -not $_.Current.IsOffscreen -and (@($_.GetSupportedPatterns() | ForEach-Object {$_.ProgrammaticName}) -contains $patternName) })
    if ($matches.Count -ne 1) { throw "Expected unique target, got $($matches.Count)" }
    $target=$matches[0]
    switch ($Action) {
        'Select' { $target.GetCurrentPattern([System.Windows.Automation.SelectionItemPattern]::Pattern).Select() }
        'Invoke' { $target.GetCurrentPattern([System.Windows.Automation.InvokePattern]::Pattern).Invoke() }
        'SetValue' { $target.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern).SetValue($Value) }
        'Expand' { $target.GetCurrentPattern([System.Windows.Automation.ExpandCollapsePattern]::Pattern).Expand() }
        'Close' {
            $handle=$app.Handle
            $target.GetCurrentPattern([System.Windows.Automation.WindowPattern]::Pattern).Close()
            $exited=$app.WaitForExit(5000)
            Save 'owned_close.json' @{utc=[DateTime]::UtcNow.ToString('o');pid=$app.Id;has_exited=$exited;exit_code=if($exited){$app.ExitCode}else{$null};cause='Normal UI close requested for this stage-owned process; not spontaneous startup exit'}
        }
    }
    Start-Sleep -Seconds 3
}
$items=@()
foreach ($el in @(Elements)) {
    $c=$el.Current
    $val=$null
    try { $val=$el.GetCurrentPattern([System.Windows.Automation.ValuePattern]::Pattern).Current.Value } catch {}
    $items += [pscustomobject]@{name=$c.Name;automation_id=$c.AutomationId;control_type=$c.ControlType.ProgrammaticName;enabled=$c.IsEnabled;offscreen=$c.IsOffscreen;value=$val;patterns=@($el.GetSupportedPatterns() | ForEach-Object {$_.ProgrammaticName})}
}
Save 'controls.json' $items
Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms
$bounds=[System.Windows.Forms.SystemInformation]::VirtualScreen
$ownedWindows=[System.Windows.Automation.AutomationElement]::RootElement.FindAll([System.Windows.Automation.TreeScope]::Children,$condition)
if ($ownedWindows.Count -eq 0) { Write-Output 'PASS UI step saved; no owned window remains to capture.'; exit 0 }
if ($ownedWindows.Count -gt 0) {
    $r=$ownedWindows[0].Current.BoundingRectangle
    if ($r.Width -gt 0 -and $r.Height -gt 0) { $bounds=New-Object Drawing.Rectangle([int]$r.Left,[int]$r.Top,[int]$r.Width,[int]$r.Height) }
}
$bitmap=New-Object Drawing.Bitmap($bounds.Width,$bounds.Height)
$graphics=[Drawing.Graphics]::FromImage($bitmap)
$graphics.CopyFromScreen($bounds.Left,$bounds.Top,0,0,$bounds.Size)
$bitmap.Save((Join-Path $out 'screen.png'),[Drawing.Imaging.ImageFormat]::Png)
$graphics.Dispose();$bitmap.Dispose()
Write-Output 'PASS UI step and visible state saved to research stage.'
