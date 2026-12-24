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

# Install the AP Rust bridge into the pinned RapidRAW host. The host remains
# the single Tauri application; AP is added as a native portrait-processing module.
$manifestPath = Join-Path $rapidrawRoot 'src-tauri/Cargo.toml'
$manifest = Get-Content -LiteralPath $manifestPath -Raw
$aiDependency = 'humanpro-ai = { path = "../../../crates/humanpro-ai", features = ["full-ai-runtime"] }'
$modelDependency = 'humanpro-models = { path = "../../../crates/humanpro-models" }'
if (-not $manifest.Contains($aiDependency)) {
    $anchor = 'image = "0.25.10"'
    if (-not $manifest.Contains($anchor)) { throw 'RapidRAW Cargo dependency anchor changed; cannot add AP crates safely.' }
    $manifest = $manifest.Replace($anchor, $anchor + [Environment]::NewLine + $aiDependency + [Environment]::NewLine + $modelDependency)
}
Set-Content -LiteralPath $manifestPath -Value $manifest -NoNewline -Encoding utf8

$aiModPath = Join-Path $rapidrawRoot 'src-tauri/src/ai/mod.rs'
$aiMod = Get-Content -LiteralPath $aiModPath -Raw
if ($aiMod -notmatch '(?m)^pub mod humanpro;$') {
    $aiMod = $aiMod.Replace("pub mod jobs;", "pub mod jobs;" + [Environment]::NewLine + "pub mod humanpro;")
}
Set-Content -LiteralPath $aiModPath -Value $aiMod -NoNewline -Encoding utf8

$libPath = Join-Path $rapidrawRoot 'src-tauri/src/lib.rs'
$lib = Get-Content -LiteralPath $libPath -Raw
$handlerAnchor = '            ai::commands::cancel_ai_task,'
$handlerEntry = '            ai::humanpro::humanpro_retouch_preview,'
if (-not $lib.Contains($handlerEntry)) {
    if (-not $lib.Contains($handlerAnchor)) { throw 'RapidRAW Tauri invoke-handler anchor changed.' }
    $lib = $lib.Replace($handlerAnchor, $handlerAnchor + [Environment]::NewLine + $handlerEntry)
}
Set-Content -LiteralPath $libPath -Value $lib -NoNewline -Encoding utf8

$humanProRust = Join-Path $PSScriptRoot 'humanpro.rs'
if (!(Test-Path $humanProRust)) { throw "AP Rust bridge source is missing: $humanProRust" }
Copy-Item -LiteralPath $humanProRust -Destination (Join-Path $rapidrawRoot 'src-tauri/src/ai/humanpro.rs') -Force

$panelSource = Join-Path $PSScriptRoot 'HumanProPanel.tsx'
if (!(Test-Path $panelSource)) { throw "AP React panel source is missing: $panelSource" }
Copy-Item -LiteralPath $panelSource -Destination (Join-Path $rapidrawRoot 'src/components/panel/right/HumanProPanel.tsx') -Force

$appPath = Join-Path $rapidrawRoot 'src/App.tsx'
$app = Get-Content -LiteralPath $appPath -Raw
$panelImport = "import HumanProPanel from './components/panel/right/HumanProPanel';"
if (-not $app.Contains($panelImport)) {
    $anchor = "import AIPanel from './components/panel/right/AIPanel';"
    if (-not $app.Contains($anchor)) { throw 'RapidRAW React AI panel import anchor changed.' }
    $app = $app.Replace($anchor, $anchor + [Environment]::NewLine + $panelImport)
}
$panelRender = '<><HumanProPanel /><AIPanel /></>'
if (-not $app.Contains($panelRender)) {
    $anchor = '<AIPanel />'
    if (-not $app.Contains($anchor)) { throw 'RapidRAW React AI panel render anchor changed.' }
    $app = $app.Replace($anchor, $panelRender)
}
Set-Content -LiteralPath $appPath -Value $app -NoNewline -Encoding utf8

Write-Host 'AP portrait bridge registered: Tauri command + HumanPro panel + shared RapidRAW ONNX environment.'


# Tauri production assets must use relative URLs; Vite's default "/" points
# WebView2 at the protocol root instead of the bundled dist directory.
$viteConfigPath = Join-Path $rapidrawRoot 'vite.config.mjs'
$viteConfig = Get-Content -LiteralPath $viteConfigPath -Raw
if ($viteConfig -notmatch '(?m)^\s*base:\s*[\x27\x22]\./[\x27\x22],?\s* Join-Path $rapidrawRoot 'src-tauri/tauri.conf.json'
$tauriConfig = Get-Content -LiteralPath $tauriConfigPath -Raw
$tauriConfig = $tauriConfig.Replace('"io.github.CyberTimon.RapidRAW"', '"io.humanpro.desktop"')
$tauriConfig = $tauriConfig.Replace('"title": "RapidRAW"', '"title": "HumanPro"')
Set-Content -LiteralPath $tauriConfigPath -Value $tauriConfig -NoNewline -Encoding utf8
) {
    $viteAnchor = '  plugins: [tailwindcss(), react()],'
    if (-not $viteConfig.Contains($viteAnchor)) { throw 'RapidRAW Vite config changed; cannot set the Tauri production asset base safely.' }
    $viteConfig = $viteConfig.Replace($viteAnchor, $viteAnchor + [Environment]::NewLine + "  base: './',")
}
Set-Content -LiteralPath $viteConfigPath -Value $viteConfig -NoNewline -Encoding utf8
Write-Host 'RapidRAW Vite production assets configured with relative paths for Tauri.'

$tauriConfigPath = Join-Path $rapidrawRoot 'src-tauri/tauri.conf.json'
$tauriConfig = Get-Content -LiteralPath $tauriConfigPath -Raw
$tauriConfig = $tauriConfig.Replace('"io.github.CyberTimon.RapidRAW"', '"io.humanpro.desktop"')
$tauriConfig = $tauriConfig.Replace('"title": "RapidRAW"', '"title": "HumanPro"')
Set-Content -LiteralPath $tauriConfigPath -Value $tauriConfig -NoNewline -Encoding utf8
