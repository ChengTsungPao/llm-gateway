<#
Start and stop the engines behind the gateway's "external" profiles, on the Windows host.

The gateway in Docker cannot start Windows programs, so these engines run on the host and the
gateway only forwards requests to them (docs/configuration.md, "External engines"). Only one
engine runs at a time: `start` stops the other one first. Before loading an Ollama profile in
the gateway, run `stop`, or the two share the 12 GB GPU and the second one spills into RAM.

    scripts\engines.ps1 start qwen4-35b-a3b-compact-32k-strata           # Strata, Qwen4-35B-A3B Compact (Strata's own pack)
    scripts\engines.ps1 start qwen4-35b-a3b-iq3xxs-32k-strata     # Strata,    Qwen4-35B-A3B UD-IQ3_XXS GGUF
    scripts\engines.ps1 start qwen4-35b-a3b-iq3xxs-32k-llamacpp   # llama.cpp, the same GGUF and settings
    scripts\engines.ps1 start qwen4-35b-a3b-iq4xs-32k-strata      # the same two for UD-IQ4_XS
    scripts\engines.ps1 start qwen4-35b-a3b-iq4xs-32k-llamacpp
    scripts\engines.ps1 start qwen4-35b-a3b-iq4xs-128k-strata     # 64k, 128k and 256k work the same way
    scripts\engines.ps1 stop
    scripts\engines.ps1 status

Paths come from .env (STRATA_CMD, STRATA_DATA_DIR, LLAMA_SERVER_QWEN4, QWEN4_GGUF, QWEN4_GGUF_IQ4XS); see .env.example.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)][ValidateSet('start', 'stop', 'status')][string]$Action,
    [Parameter(Position = 1)][string]$Name,
    [switch]$NonNativeOnly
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

# Unsloth GGUFs of Qwen4-35B-A3B: .env setting with the first shard's path, Strata's name for the quant, and how many
# MoE layers llama.cpp keeps on the CPU so the rest fits in 12 GB of VRAM (bigger quant, more layers on the CPU)
$Ggufs = @{
    'iq3xxs' = @{ Path = 'QWEN4_GGUF';       Strata = 'ud-iq3_xxs'; CpuMoe = 'QWEN4_N_CPU_MOE';       CpuMoeDefault = '24' }
    'iq4xs'  = @{ Path = 'QWEN4_GGUF_IQ4XS'; Strata = 'ud-iq4_xs';  CpuMoe = 'QWEN4_N_CPU_MOE_IQ4XS'; CpuMoeDefault = '27' }
}

function Stop-Strata {
    $strata = Setting 'STRATA_CMD'
    if (Test-Path $strata) { & cmd /c "`"$strata`" launch --stop" | Out-Null }
}
function Stop-PortProcess([int]$Port, [string]$ProcName) {
    if ($Port -le 0) { return }
    Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | ForEach-Object {
        $p = Get-Process -Id $_.OwningProcess -ErrorAction SilentlyContinue
        if ($p -and (-not $ProcName -or $p.ProcessName -eq $ProcName)) {
            Stop-Process -Id $p.Id -Force
            $p.WaitForExit(15000) | Out-Null
        }
    }
}
function Stop-Llama {
    # only a llama-server listening on our port, never Ollama's own runners
    Stop-PortProcess $LlamaPort 'llama-server'
}
function Stop-RegisteredEngines([switch]$SkipNative) {
    $cfgPath = "$root\config.json"
    if (-not (Test-Path $cfgPath)) {
        if (-not $SkipNative) { Stop-Strata }
        Stop-Llama
        return
    }
    $cfg = Get-Content $cfgPath -Raw | ConvertFrom-Json
    if (-not $cfg.engines) {
        if (-not $SkipNative) { Stop-Strata }
        Stop-Llama
        return
    }
    foreach ($prop in $cfg.engines.PSObject.Properties) {
        $eng = $prop.Value
        if ($SkipNative -and $eng.native_unload) { continue }
        if ($eng.stop) {
            $cmdLine = [regex]::Replace([string]$eng.stop, '\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}', {
                param($m)
                try { Setting $m.Groups[1].Value $m.Groups[2].Value } catch { '' }
            }).Trim()
            if ($cmdLine -and -not $cmdLine.StartsWith('launch ')) {
                & cmd /c $cmdLine | Out-Null
            }
        }
        if ($eng.port -and $eng.process) {
            Stop-PortProcess ([int]$eng.port) ([string]$eng.process)
        }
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
    'stop' { Stop-RegisteredEngines -SkipNative:$NonNativeOnly; 'stopped'; break }
    'status' {
        foreach ($u in "http://127.0.0.1:$StrataPort", "http://127.0.0.1:$LlamaPort") {
            try { $null = Invoke-WebRequest -UseBasicParsing -TimeoutSec 3 "$u/v1/models"; "$u : serving" } catch { "$u : not running" }
        }
        break
    }
    'start' {
        switch ($Name) {
            'qwen4-35b-a3b-compact-32k-strata' {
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
            { $_ -match '^qwen4-35b-a3b-(iq3xxs|iq4xs)-(32|64|128|256)k-(strata|llamacpp)$' } {
                # One Unsloth GGUF, run on either engine with the same settings: one request, no MTP, no vision; the context comes from the name.
                $null = $Name -match '^qwen4-35b-a3b-(iq3xxs|iq4xs)-(32|64|128|256)k-(strata|llamacpp)$'   # a switch condition's $Matches does not reach this block
                # Strata keeps 8 GiB of RAM free by default and reads the other experts from the SSD; with 1 GiB they all fit in RAM on this 32 GB PC (2026-12-20).
                $q = $Ggufs[$Matches[1]]; $engine = $Matches[3]
                $gguf = Setting $q.Path
                $ctx = [int](Setting 'QWEN4_CONTEXT' ([string]([int]$Matches[2] * 1024)))   # from the profile name; the same on both engines
                if ($engine -eq 'strata') {
                    Stop-Llama
                    $strata = Setting 'STRATA_CMD'
                    $env:STRATA_DATA_DIR = Setting 'STRATA_DATA_DIR'
                    $env:STRATA_ALLOWED_HOSTS = 'host.docker.internal'
                    # 256K keeps 2.6 GiB of its KV cache in RAM, so the automatic expert cache no longer leaves room for every other
                    # expert there. With the display on the integrated GPU, 4200 experts fit in 12 GB of VRAM beside bge-m3, and the
                    # smaller prompt chunks keep the borrowed slots in RAM too: 0 SSD reads (2026-12-28). Set QWEN4_EXPERT_CACHE_256K=auto
                    # when the display uses the same card.
                    $fit = ''
                    if ($Name -eq 'qwen4-35b-a3b-iq4xs-256k-strata') {
                        $cache = Setting 'QWEN4_EXPERT_CACHE_256K' '4200'
                        if ($cache -ne 'auto') { $fit = "--set expert-cache=$cache --set prefill=2048 --set vram-reserve-mib=128 " }
                    }
                    & cmd /c "`"$strata`" launch --family qwen4-35b-a3b --model $($q.Strata) --model-path `"$(Split-Path $gguf)`" --data-dir `"$env:STRATA_DATA_DIR`" --access local --port $StrataPort --context $($ctx / 1024)k --vision off --parallel 1 --mtp off --ram-budget-gib 8 --vram-budget-gib 10 --set STRATA_RESIDENT_HEADROOM_GIB=1 $fit--restart --no-tui --yes"
                    if ($LASTEXITCODE -ne 0) { throw "strata launch failed ($LASTEXITCODE)" }
                    Wait-Ready "http://127.0.0.1:$StrataPort" 1200
                    "ready: http://127.0.0.1:$StrataPort (gateway: http://host.docker.internal:$StrataPort)"
                    break
                }
                Stop-Strata; Stop-Llama
                $server = Setting 'LLAMA_SERVER_QWEN4'
                $nCpuMoe = Setting $q.CpuMoe $q.CpuMoeDefault
                New-Item -ItemType Directory -Force "$root\logs" | Out-Null
                $log = "$root\logs\engine-$Name.log"
                # Ollama's bundled llama-server keeps its CUDA backend in a subfolder, which it does not search on its own
                $cuda = Get-ChildItem (Split-Path $server) -Directory -Filter 'cuda_v*' -ErrorAction SilentlyContinue |
                    Sort-Object Name -Descending | Where-Object { Test-Path "$($_.FullName)\ggml-cuda.dll" } | Select-Object -First 1
                if ($cuda) { $env:GGML_BACKEND_PATH = "$($cuda.FullName)\ggml-cuda.dll"; $env:PATH = "$($cuda.FullName);$env:PATH" }
                # --cache-ram 0 drops llama-server's 8 GB prompt cache in RAM, which on a 32 GB machine
                # pushes free RAM under 1 GB; Strata has no such cache, so the two stay comparable
                $llamaArgs = @('-m', $gguf, '-c', "$ctx", '-np', '1', '--host', '127.0.0.1', '--port', "$LlamaPort", '--jinja',
                          '-fa', 'on', '-ngl', '99', '--n-cpu-moe', $nCpuMoe, '--cache-ram', '0', '--alias', "qwen4-35b-a3b-$($q.Strata)")   # the id Strata serves the same GGUF as
                $proc = Start-Process -FilePath $server -ArgumentList $llamaArgs -WindowStyle Hidden -PassThru `
                    -RedirectStandardOutput $log -RedirectStandardError "$log.err"
                Wait-Ready "http://127.0.0.1:$LlamaPort" 600 $proc
                "ready: http://127.0.0.1:$LlamaPort (gateway: http://host.docker.internal:$LlamaPort), log $log"
            }
            default { throw "unknown profile '$Name'; use qwen4-35b-a3b-compact-32k-strata or qwen4-35b-a3b-<iq3xxs|iq4xs>-<32|64|128|256>k-<strata|llamacpp>" }
        }
    }
}
