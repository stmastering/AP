$ErrorActionPreference = 'Stop'
$runtime = Join-Path $PSScriptRoot 'native-runtime'
$adapter = Join-Path $runtime 'ap_litert_smoke.dll'
$litert = Join-Path $runtime 'libLiteRt.dll'
if (!(Test-Path $adapter) -or !(Test-Path $litert)) {
    throw "Не найдены нативные библиотеки в $runtime. Переустановите AP или восстановите файлы."
}
[Environment]::SetEnvironmentVariable('AP_ABPN_BACKEND', 'native', 'User')
[Environment]::SetEnvironmentVariable('AP_ABPN_NATIVE_LIBRARY', $adapter, 'User')
Write-Host 'Нативный ABPN backend включён для текущего пользователя.'
Write-Host 'Полностью закройте AP и запустите его снова.'
Write-Host 'Для возврата к Python LiteRT запустите Disable-Native-ABPN.ps1.'
