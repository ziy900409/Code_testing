param([Parameter(Mandatory=$true)][string]$Report,[Parameter(Mandatory=$true)][string]$DataRoot,[ValidatePattern('^pdf_visual_review(_[0-9]+)?$')][string]$OutputName='pdf_visual_review',[ValidateRange(1,1000)][int[]]$Pages=@(8,9,10,11))
$ErrorActionPreference='Stop'
$out=Join-Path $Report $OutputName
if(Test-Path -LiteralPath $out){throw 'Existing output refused'}
New-Item -ItemType Directory -Path $out | Out-Null
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null=[Windows.Storage.StorageFile,Windows.Storage,ContentType=WindowsRuntime]
$null=[Windows.Data.Pdf.PdfDocument,Windows.Data.Pdf,ContentType=WindowsRuntime]
$null=[Windows.Storage.Streams.InMemoryRandomAccessStream,Windows.Storage.Streams,ContentType=WindowsRuntime]
$null=[Windows.Foundation.IAsyncAction,Windows.Foundation,ContentType=WindowsRuntime]
$asTask=([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {$_.Name -eq 'AsTask' -and $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'})[0]
$asAction=([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {$_.Name -eq 'AsTask' -and -not $_.IsGenericMethod -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction'})[0]
function Await($operation,[type]$resultType){$task=$asTask.MakeGenericMethod($resultType).Invoke($null,@($operation));$task.Wait();return $task.Result}
$evidence=Get-Content -LiteralPath (Join-Path $Report 'acquisition_chain/evidence.json') -Raw -Encoding UTF8 | ConvertFrom-Json
$candidates=@($evidence.documents | Where-Object {$_.path -like '*.pdf' -and $_.parts.Count -gt 3 -and (Test-Path -LiteralPath ([IO.Path]::ChangeExtension((Join-Path $DataRoot $_.path),'pptx')))})
if($candidates.Count -ne 1){throw 'Expected one retained proposal PDF with source slides'}
$source=Join-Path $DataRoot $candidates[0].path
$before=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
$file=Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($source.Replace('/','\'))) ([Windows.Storage.StorageFile])
$pdf=Await ([Windows.Data.Pdf.PdfDocument]::LoadFromFileAsync($file)) ([Windows.Data.Pdf.PdfDocument])
$rows=@()
# Method slides identified in retained slide XML, plus adjacent context. 1-based locators.
foreach($pageNumber in $Pages){
    if($pageNumber -gt $pdf.PageCount){throw 'Page out of range'}
    $page=$pdf.GetPage($pageNumber-1)
    $stream=New-Object Windows.Storage.Streams.InMemoryRandomAccessStream
    $options=New-Object Windows.Data.Pdf.PdfPageRenderOptions
    $options.DestinationWidth=1600
    $operation=$page.RenderToStreamAsync($stream,$options)
    $renderTask=$asAction.Invoke($null,@($operation))
    $renderTask.Wait()
    $stream.Seek(0)
    $inputStream=[System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
    $path=Join-Path $out ('page_'+$pageNumber+'.png')
    $outputStream=[IO.File]::Open($path,[IO.FileMode]::CreateNew)
    $inputStream.CopyTo($outputStream);$outputStream.Dispose();$inputStream.Dispose();$stream.Dispose();$page.Dispose()
    $rows += @{page=$pageNumber;file=[IO.Path]::GetFileName($path);sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant()}
}
$after=(Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
if($before -ne $after){throw 'Source changed'}
$result=@{source=$candidates[0].path;before_sha256=$before;after_sha256=$after;renderer='Windows.Data.Pdf built-in; process-local only';pages=$rows;command_line=[Environment]::CommandLine;utc=[DateTime]::UtcNow.ToString('o');limits='Selected method pages only; no OCR or inference of trial-active settings.'}
[IO.File]::WriteAllText((Join-Path $out 'render.json'),($result|ConvertTo-Json -Depth 6),(New-Object Text.UTF8Encoding($false)))
Write-Output 'PASS selected method pages rendered locally; source hash unchanged.'
