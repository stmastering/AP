$ErrorActionPreference = 'Stop'

$rapidrawRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../vendor/rapidraw')).Path
$expectedCommit = '1ffa50dc1d45c9514846c4054d69cab42862db56'
$actualCommit = (& git -C $rapidrawRoot rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0) {
    throw 'Unable to read the checked-out RapidRAW submodule commit.'
}
if ($actualCommit -ne $expectedCommit) {
    throw "RapidRAW source drifted: expected $expectedCommit, found $actualCommit. Review and update this patch deliberately."
}

$modelsPath = Join-Path $rapidrawRoot 'src-tauri/src/ai/models.rs'
$content = Get-Content -LiteralPath $modelsPath -Raw
$privateSignature = "fn environment() -> ort::Result<&'static Environment> {"
$publicSignature = "pub fn shared_environment() -> ort::Result<&'static Environment> {"
$privateCall = 'Session::builder(environment()?)?'
$publicCall = 'Session::builder(shared_environment()?)?'

if ($content.Contains($privateSignature)) {
    $content = $content.Replace($privateSignature, $publicSignature)
} elseif (-not $content.Contains($publicSignature)) {
    throw 'RapidRAW ONNX environment function did not match the reviewed source.'
}

if ($content.Contains($privateCall)) {
    $content = $content.Replace($privateCall, $publicCall)
} elseif (-not $content.Contains($publicCall)) {
    throw 'RapidRAW session builder did not match the reviewed source.'
}

Set-Content -LiteralPath $modelsPath -Value $content -NoNewline -Encoding utf8
Write-Host 'AP bridge applied: RapidRAW exposes its process-wide ONNX Environment as ai::models::shared_environment().'
