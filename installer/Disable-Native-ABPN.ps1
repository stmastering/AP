[Environment]::SetEnvironmentVariable('AP_ABPN_BACKEND', $null, 'User')
[Environment]::SetEnvironmentVariable('AP_ABPN_NATIVE_LIBRARY', $null, 'User')
Write-Host 'Переопределения удалены. AP вернётся к стандартному Python LiteRT после перезапуска.'
