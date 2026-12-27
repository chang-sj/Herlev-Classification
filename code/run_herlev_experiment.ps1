# Herlev 专家 GT vs PGU 一条龙（PowerShell 包装）
# 示例: .\run_herlev_experiment.ps1 -Track expert -FreshExpertRun -NoReuseArtifacts

param(
    [ValidateSet("all", "expert", "pgu-seg", "pgu-cls", "pgu")]
    [string]$Track = "all",
    [string]$FromStep,
    [string]$ToStep,
    [switch]$DryRun,
    [switch]$EnsureExpertGtCache,
    [switch]$RetrainPgu,
    [switch]$RetrainPguCls,
    [switch]$RetrainExpertCls,
    [switch]$RetrainCls,
    [switch]$FreshPguRun,
    [switch]$FreshPguClsRun,
    [switch]$FreshExpertRun,
    [switch]$FreshExpertClsRun,
    [switch]$NoReuseArtifacts,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$pyArgs = @(
    "run_herlev_experiment.py",
    "--track", $Track
)
if ($FromStep) { $pyArgs += @("--from-step", $FromStep) }
if ($ToStep) { $pyArgs += @("--to-step", $ToStep) }
if ($DryRun) { $pyArgs += "--dry-run" }
if ($EnsureExpertGtCache) { $pyArgs += "--ensure-expert-gt-cache" }
if ($RetrainPgu) { $pyArgs += "--retrain-pgu" }
if ($RetrainPguCls) { $pyArgs += "--retrain-pgu-cls" }
if ($RetrainExpertCls) { $pyArgs += "--retrain-expert-cls" }
if ($RetrainCls) { $pyArgs += "--retrain-cls" }
if ($FreshPguRun) { $pyArgs += "--fresh-pgu-run" }
if ($FreshPguClsRun) { $pyArgs += "--fresh-pgu-cls-run" }
if ($FreshExpertRun) { $pyArgs += "--fresh-expert-run" }
if ($FreshExpertClsRun) { $pyArgs += "--fresh-expert-cls-run" }
if ($NoReuseArtifacts) { $pyArgs += "--no-reuse-artifacts" }
if ($ExtraArgs) { $pyArgs += $ExtraArgs }

Write-Host "python $($pyArgs -join ' ')" -ForegroundColor Cyan
& python @pyArgs
exit $LASTEXITCODE
