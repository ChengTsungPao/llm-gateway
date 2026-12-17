<#
Start and stop the engines behind the gateway's "external" profiles, on the Windows host.

The gateway in Docker cannot start Windows programs, so these engines run on the host and the
gateway only forwards requests to them (docs/configuration.md, "External engines"). Only one
engine runs at a time: `start` stops the other one first. Before loading an Ollama profile in
the gateway, run `stop`, or the two share the 12 GB GPU and the second one spills into RAM.

    scripts\engines.ps1 start qwen4-35b-a3b-compact           # Strata, Qwen4-35B-A3B Compact (Strata's own pack)
    scripts\engines.ps1 start qwen4-35b-a3b-iq3xxs-strata     # Strata,    Qwen4-35B-A3B UD-IQ3_XXS GGUF
    scripts\engines.ps1 start qwen4-35b-a3b-iq3xxs-llamacpp   # llama.cpp, the same GGUF and settings
    scripts\engines.ps1 stop
    scripts\engines.ps1 status

Paths come from .env (STRATA_CMD, STRATA_DATA_DIR, LLAMA_SERVER_QWEN4, QWEN4_GGUF); see .env.example.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)][ValidateSet('start', 'stop', 'status')][string]$Action,
    [Parameter(Position = 1)][string]$Name
)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

# .env next to config.json; real environment variables win, as in the gateway
$envFile = @{}
if (Test-Path "$root\.env") {
    foreach ($line in Get-Content "$root\.env") {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^#]*)') { $envFile[$Matches[1]] = $Matches[2].Trim().Trim('"', "'") }
    }
}
function Setting([string]$name, [string]$default = '') {
    $v = [Environment]::GetEnvironmentVariable($name)
    if ($v) { return $v }
    if ($envFile.ContainsKey($name) -and $envFile[$name]) { return $envFile[$name] }
    if ($default) { return $default }
    throw "$name is not set (add it to .env; see .env.example)"
}

$StrataPort = 8080
$LlamaPort = 8793

function Stop-Strata {
    $strata = Setting 'STRATA_CMD'
    if (Test-Path $strata) { & cmd /c "`"$strata`" launch --stop" | Out-Null }
}
function Stop-Llama {
    # only a llama-server listening on our port, never Ollama's own runners
    Get-NetTCPConnection -LocalPort $LlamaPort -State Listen -ErrorAction SilentlyContinue | ForEach-Object {
        $p = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue
        if ($p -and $p.ProcessName -eq 'llama-server') { Stop-Process -Id $p.Id -Force; $p.WaitForExit(15000) | Out-Null }
    }
}
function Wait-Ready([string]$url, [int]$seconds, [System.Diagnostics.Process]$proc = $null) {
    $deadline = (Get-Date).AddSeconds($seconds)
    while ((Get-Date) -lt $deadline) {
        if ($proc -and $proc.HasExited) { throw "the engine exited during startup (see its log)" }
        try { if ((Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "$url/v1/models").StatusCode -eq 200) { return } } catch { }
        Start-Sleep -Seconds 2
    }
    throw "the engine did not answer at $url within $seconds s"
}

switch ($Action) {
    'stop' { Stop-Strata; Stop-Llama; 'stopped'; break }
    'status' {
        foreach ($u in "http://127.0.0.1:$StrataPort", "http://127.0.0.1:$LlamaPort") {
            try { $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "$u/v1/models"; "$u : serving" } catch { "$u : not running" }
        }
        break
    }
    'start' {
        switch ($Name) {
            'qwen4-35b-a3b-compact' {
                Stop-Llama
                $strata = Setting 'STRATA_CMD'
                $env:STRATA_DATA_DIR = Setting 'STRATA_DATA_DIR'
                # The gateway reaches Strata as host.docker.internal; Strata still listens on 127.0.0.1 only.
                $env:STRATA_ALLOWED_HOSTS = 'host.docker.internal'
                # 32K context and RAM/VRAM budgets: 128K with no limits froze a 32 GB PC (2026-12-17).
                & cmd /c "`"$strata`" launch --family qwen4-35b-a3b --model Compact --data-dir `"$env:STRATA_DATA_DIR`" --access local --port $StrataPort --context 32k --vision off --parallel 1 --ram-budget-gib 8 --vram-budget-gib 10 --restart --no-tui --yes"
                if ($LASTEXITCODE -ne 0) { throw "strata launch failed ($LASTEXITCODE)" }
                Wait-Ready "http://127.0.0.1:$StrataPort" 600
                "ready: http://127.0.0.1:$StrataPort (gateway: http://host.docker.internal:$StrataPort)"
            }
            'qwen4-35b-a3b-iq3xxs-strata' {
                # The same GGUF and settings as the llama.cpp profile: 16K, one request, no MTP drafting, no vision.
                Stop-Llama
                $strata = Setting 'STRATA_CMD'
                $env:STRATA_DATA_DIR = Setting 'STRATA_DATA_DIR'
                $env:STRATA_ALLOWED_HOSTS = 'host.docker.internal'
                $dir = Split-Path (Setting 'QWEN4_GGUF')
                & cmd /c "`"$strata`" launch --family qwen4-35b-a3b --model ud-iq3_xxs --model-path `"$dir`" --data-dir `"$env:STRATA_DATA_DIR`" --access local --port $StrataPort --context 16k --vision off --parallel 1 --mtp off --ram-budget-gib 8 --vram-budget-gib 10 --restart --no-tui --yes"
                if ($LASTEXITCODE -ne 0) { throw "strata launch failed ($LASTEXITCODE)" }
                Wait-Ready "http://127.0.0.1:$StrataPort" 1200
                "ready: http://127.0.0.1:$StrataPort (gateway: http://host.docker.internal:$StrataPort)"
            }
            'qwen4-35b-a3b-iq3xxs-llamacpp' {
                Stop-Strata; Stop-Llama
                $server = Setting 'LLAMA_SERVER_QWEN4'
                $gguf = Setting 'QWEN4_GGUF'
                $nCpuMoe = Setting 'QWEN4_N_CPU_MOE' '24'
                New-Item -ItemType Directory -Force "$root\logs" | Out-Null
                $log = "$root\logs\engine-qwen4-35b-a3b-iq3xxs-llamacpp.log"
                # Ollama's bundled llama-server keeps its CUDA backend in a subfolder, which it does not search on its own
                $cuda = Get-ChildItem (Split-Path $server) -Directory -Filter 'cuda_v*' -ErrorAction SilentlyContinue |
                    Sort-Object Name -Descending | Where-Object { Test-Path "$($_.FullName)\ggml-cuda.dll" } | Select-Object -First 1
                if ($cuda) { $env:GGML_BACKEND_PATH = "$($cuda.FullName)\ggml-cuda.dll"; $env:PATH = "$($cuda.FullName);$env:PATH" }
                # same context and one request at a time as the Strata profile of the same GGUF; --cache-ram 0 drops
                # llama-server's 8 GB prompt cache in RAM, which on a 32 GB machine pushes free RAM under 1 GB
                $llamaArgs = @('-m', $gguf, '-c', '16384', '-np', '1', '--host', '127.0.0.1', '--port', "$LlamaPort", '--jinja',
                          '-fa', 'on', '-ngl', '99', '--n-cpu-moe', $nCpuMoe, '--cache-ram', '0', '--alias', 'qwen4-35b-a3b')
                $proc = Start-Process -FilePath $server -ArgumentList $llamaArgs -WindowStyle Hidden -PassThru `
                    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
                Wait-Ready "http://127.0.0.1:$LlamaPort" 600 $proc
                "ready: http://127.0.0.1:$LlamaPort (gateway: http://host.docker.internal:$LlamaPort), log $log"
            }
            default { throw "unknown profile '$Name'; use qwen4-35b-a3b-compact, qwen4-35b-a3b-iq3xxs-strata or qwen4-35b-a3b-iq3xxs-llamacpp" }
        }
    }
}
