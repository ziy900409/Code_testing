param([Parameter(Mandatory=$true)][string]$OutputPath, [switch]$Launch, [int]$ProcessId=0)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $OutputPath) { throw 'Existing output refused' }
Add-Type -AssemblyName UIAutomationClient
Add-Type -AssemblyName UIAutomationTypes
$executable = 'C:/Program Files (x86)/Delsys, Inc/Trigno Discover/TrignoDiscover.exe'
if ($Launch) {
    if (Get-Process -Name TrignoDiscover -ErrorAction SilentlyContinue) { throw 'An existing Discover session is present; refusing to take it over' }
    $app = Start-Process -FilePath $executable -WorkingDirectory (Split-Path -Parent $executable) -WindowStyle Hidden -PassThru
    $ProcessId = $app.Id
    Start-Sleep -Seconds 8
}
if ($ProcessId -le 0) { throw 'No process specified' }
$condition = New-Object System.Windows.Automation.PropertyCondition([System.Windows.Automation.AutomationElement]::ProcessIdProperty, $ProcessId)
$windows = [System.Windows.Automation.AutomationElement]::RootElement.FindAll([System.Windows.Automation.TreeScope]::Children, $condition)
$items = @()
foreach ($window in $windows) {
    $elements = $window.FindAll([System.Windows.Automation.TreeScope]::Subtree,[System.Windows.Automation.Condition]::TrueCondition)
    foreach ($element in $elements) {
        $current = $element.Current
        $items += [pscustomobject]@{name=$current.Name;automation_id=$current.AutomationId;control_type=$current.ControlType.ProgrammaticName;enabled=$current.IsEnabled;offscreen=$current.IsOffscreen}
    }
}
$result = [pscustomobject]@{utc=[DateTime]::UtcNow.ToString('o');process_id=$ProcessId;process_exists=[bool](Get-Process -Id $ProcessId -ErrorAction SilentlyContinue);launched=[bool]$Launch;executable=$executable;controls=$items;scope='Read-only UI Automation inspection. No activation, device connection, acquisition, project import or export action.'}
[System.IO.File]::WriteAllText($OutputPath, ($result | ConvertTo-Json -Depth 8), (New-Object System.Text.UTF8Encoding($false)))
Write-Output 'GUI inspection saved to the requested research-data report.'
