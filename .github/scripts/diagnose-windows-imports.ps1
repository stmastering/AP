param(
    [Parameter(Mandatory = $true)]
    [string]$Executable,
    [Parameter(Mandatory = $true)]
    [string]$Dumpbin,
    [Parameter(Mandatory = $true)]
    [string]$DllDirectory
)

$ErrorActionPreference = 'Stop'

Write-Host "--- Windows import compatibility ---"
$os = Get-CimInstance Win32_OperatingSystem
Write-Host "OS: $($os.Caption) $($os.Version) build $($os.BuildNumber)"
Write-Host "Executable: $Executable"

if (!(Test-Path -LiteralPath $Executable)) {
    throw "Executable not found: $Executable"
}

$imports = @(& $Dumpbin /nologo /imports $Executable)
if ($LASTEXITCODE -ne 0) {
    throw "dumpbin failed to inspect imports for $Executable"
}

$importMap = [System.Collections.Generic.Dictionary[string, System.Collections.Generic.List[object]]]::new([System.StringComparer]::OrdinalIgnoreCase)
$currentDll = $null

foreach ($line in $imports) {
    # dumpbin appends PE section details after the import table. Do not
    # interpret the Summary section (.text/.data/etc.) as imported symbols.
    if ($line -match '^\s{2}Summary\s* '^\s{4}([A-Za-z0-9_.-]+\.dll)\s*$') {
        $currentDll = $Matches[1]
        if (!$importMap.ContainsKey($currentDll)) {
            $importMap[$currentDll] = [System.Collections.Generic.List[object]]::new()
        }
        continue
    }

    if (!$currentDll) { continue }

    if ($line -match '^\s+Ordinal\s+(\d+)\s*$') {
        $importMap[$currentDll].Add([pscustomobject]@{ Name = $null; Ordinal = [int]$Matches[1] })
        continue
    }

    if ($line -match '^\s+[0-9A-Fa-f]+\s+(\S+)\s*$') {
        $name = $Matches[1]
        if ($name -notin @('Import', 'Address', 'Name', 'Table', 'time', 'date', 'stamp')) {
            $importMap[$currentDll].Add([pscustomobject]@{ Name = $name; Ordinal = $null })
        }
    }
}

if ($importMap.Count -eq 0) {
    throw "No import libraries were parsed from dumpbin output"
}

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class NativeImportProbe {
    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern IntPtr LoadLibraryW(string path);
    [DllImport("kernel32", CharSet = CharSet.Ansi, SetLastError = true)]
    public static extern IntPtr GetProcAddress(IntPtr module, string name);
    [DllImport("kernel32", SetLastError = true)]
    public static extern IntPtr GetProcAddress(IntPtr module, IntPtr ordinal);
    [DllImport("kernel32", SetLastError = true)]
    public static extern bool FreeLibrary(IntPtr module);
    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern bool SetDllDirectoryW(string path);
}
'@

if (![NativeImportProbe]::SetDllDirectoryW($DllDirectory)) {
    throw "SetDllDirectoryW failed with Win32 error $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
}

$missing = [System.Collections.Generic.List[string]]::new()
$activationContextImports = [System.Collections.Generic.List[string]]::new()
$loaded = 0
$checked = 0

foreach ($dllName in $importMap.Keys) {
    $module = [NativeImportProbe]::LoadLibraryW($dllName)
    if ($module -eq [IntPtr]::Zero) {
        $errorCode = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
        $missing.Add("$dllName could not be loaded (Win32 error $errorCode)")
        continue
    }

    $loaded++
    try {
        foreach ($symbol in $importMap[$dllName]) {
            # TaskDialogIndirect is exported by ComCtl32 v6, selected through
            # the EXE's embedded Common-Controls activation-context manifest.
            # This PowerShell process has its own v5 context, so GetProcAddress
            # here would be a false negative. The package step validates the
            # embedded manifest and then launches the real EXE as the final check.
            if ($dllName -ieq 'comctl32.dll' -and $symbol.Name -eq 'TaskDialogIndirect') {
                $activationContextImports.Add("$dllName!$($symbol.Name)")
                continue
            }

            $address = if ($null -ne $symbol.Ordinal) {
                [NativeImportProbe]::GetProcAddress($module, [IntPtr]$symbol.Ordinal)
            } else {
                [NativeImportProbe]::GetProcAddress($module, [string]$symbol.Name)
            }
            $checked++

            if ($address -eq [IntPtr]::Zero) {
                $label = if ($null -ne $symbol.Ordinal) { "#$($symbol.Ordinal)" } else { $symbol.Name }
                $errorCode = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
                $missing.Add("$dllName!$label is missing (Win32 error $errorCode)")
            }
        }
    }
    finally {
        [void][NativeImportProbe]::FreeLibrary($module)
    }
}

Write-Host "Imported DLLs resolved: $loaded / $($importMap.Count)"
Write-Host "Imported symbols checked: $checked"
if ($activationContextImports.Count -gt 0) {
    Write-Host "Activation-context imports validated by embedded manifest + real process startup:"
    foreach ($item in $activationContextImports) { Write-Host "  $item" }
}
if ($missing.Count -gt 0) {
    Write-Host "Unresolved imports:"
    foreach ($item in $missing) { Write-Host "  $item" }
    throw "Found $($missing.Count) unresolved executable imports"
}

Write-Host "All executable imports resolved successfully."
) { break }

    if ($line -match '^\s{4}([A-Za-z0-9_.-]+\.dll)\s*$') {
        $currentDll = $Matches[1]
        if (!$importMap.ContainsKey($currentDll)) {
            $importMap[$currentDll] = [System.Collections.Generic.List[object]]::new()
        }
        continue
    }

    if (!$currentDll) { continue }

    if ($line -match '^\s+Ordinal\s+(\d+)\s*$') {
        $importMap[$currentDll].Add([pscustomobject]@{ Name = $null; Ordinal = [int]$Matches[1] })
        continue
    }

    if ($line -match '^\s+[0-9A-Fa-f]+\s+(\S+)\s*$') {
        $name = $Matches[1]
        if ($name -notin @('Import', 'Address', 'Name', 'Table', 'time', 'date', 'stamp')) {
            $importMap[$currentDll].Add([pscustomobject]@{ Name = $name; Ordinal = $null })
        }
    }
}

if ($importMap.Count -eq 0) {
    throw "No import libraries were parsed from dumpbin output"
}

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class NativeImportProbe {
    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern IntPtr LoadLibraryW(string path);
    [DllImport("kernel32", CharSet = CharSet.Ansi, SetLastError = true)]
    public static extern IntPtr GetProcAddress(IntPtr module, string name);
    [DllImport("kernel32", SetLastError = true)]
    public static extern IntPtr GetProcAddress(IntPtr module, IntPtr ordinal);
    [DllImport("kernel32", SetLastError = true)]
    public static extern bool FreeLibrary(IntPtr module);
    [DllImport("kernel32", CharSet = CharSet.Unicode, SetLastError = true)]
    public static extern bool SetDllDirectoryW(string path);
}
'@

if (![NativeImportProbe]::SetDllDirectoryW($DllDirectory)) {
    throw "SetDllDirectoryW failed with Win32 error $([Runtime.InteropServices.Marshal]::GetLastWin32Error())"
}

$missing = [System.Collections.Generic.List[string]]::new()
$loaded = 0
$checked = 0

foreach ($dllName in $importMap.Keys) {
    $module = [NativeImportProbe]::LoadLibraryW($dllName)
    if ($module -eq [IntPtr]::Zero) {
        $errorCode = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
        $missing.Add("$dllName could not be loaded (Win32 error $errorCode)")
        continue
    }

    $loaded++
    try {
        foreach ($symbol in $importMap[$dllName]) {
            $address = if ($null -ne $symbol.Ordinal) {
                [NativeImportProbe]::GetProcAddress($module, [IntPtr]$symbol.Ordinal)
            } else {
                [NativeImportProbe]::GetProcAddress($module, [string]$symbol.Name)
            }
            $checked++

            if ($address -eq [IntPtr]::Zero) {
                $label = if ($null -ne $symbol.Ordinal) { "#$($symbol.Ordinal)" } else { $symbol.Name }
                $errorCode = [Runtime.InteropServices.Marshal]::GetLastWin32Error()
                $missing.Add("$dllName!$label is missing (Win32 error $errorCode)")
            }
        }
    }
    finally {
        [void][NativeImportProbe]::FreeLibrary($module)
    }
}

Write-Host "Imported DLLs resolved: $loaded / $($importMap.Count)"
Write-Host "Imported symbols checked: $checked"
if ($missing.Count -gt 0) {
    Write-Host "Unresolved imports:"
    foreach ($item in $missing) { Write-Host "  $item" }
    throw "Found $($missing.Count) unresolved executable imports"
}

Write-Host "All executable imports resolved successfully."
