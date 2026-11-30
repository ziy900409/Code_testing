param([Parameter(Mandatory=$true)][string]$OutputPath)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $OutputPath) { throw 'Existing inventory output refused' }
$registryErrors = @()
$entries = @(Get-ItemProperty 'HKLM:/Software/Microsoft/Windows/CurrentVersion/Uninstall/*','HKLM:/Software/WOW6432Node/Microsoft/Windows/CurrentVersion/Uninstall/*','HKCU:/Software/Microsoft/Windows/CurrentVersion/Uninstall/*' -ErrorAction SilentlyContinue -ErrorVariable +registryErrors | Where-Object { $_.DisplayName -match 'Delsys|EMGworks|Cortex|Trigno|Data Translation' } | Select-Object DisplayName,DisplayVersion,InstallLocation,DisplayIcon,InstallDate,PSPath)
$roots = @('C:/Program Files/Delsys, Inc','C:/Program Files (x86)/Delsys, Inc','C:/Program Files/EMGworks','C:/Program Files (x86)/EMGworks')
$files = @()
$searched = @()
foreach ($folder in $roots) {
    $exists = Test-Path -LiteralPath $folder
    $searched += [pscustomobject]@{path=$folder;exists=$exists}
    if (-not $exists) { continue }
    foreach ($item in (Get-ChildItem -LiteralPath $folder -Recurse -File | Where-Object { $_.Extension -eq '.exe' -or $_.Name -match '^(Delsys\.(File|Master)|TrignoDiscover).*\.(dll|json)$' })) {
        $sig = Get-AuthenticodeSignature -LiteralPath $item.FullName
        $files += [pscustomobject]@{path=$item.FullName;bytes=$item.Length;mtime_utc=$item.LastWriteTimeUtc.ToString('o');file_version=$item.VersionInfo.FileVersion;product_version=$item.VersionInfo.ProductVersion;sha256=(Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLower();signature_status=[string]$sig.Status;signer_subject=if ($sig.SignerCertificate) {$sig.SignerCertificate.Subject} else {$null}}
    }
}
$result = [pscustomobject]@{utc=[DateTime]::UtcNow.ToString('o');registry=$entries;registry_errors=@($registryErrors | ForEach-Object { [string]$_ });searched=$searched;files=$files;scope='Read-only registry and listed vendor installation directories. Current versions only, not historical acquisition/export versions.'}
$json = $result | ConvertTo-Json -Depth 8
[System.IO.File]::WriteAllText($OutputPath, $json, (New-Object System.Text.UTF8Encoding($false)))
