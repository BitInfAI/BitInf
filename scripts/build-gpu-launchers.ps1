# Build the BitInf CUDA launcher DLL and device module images on Windows.
# Usage:
#   powershell -ExecutionPolicy Bypass -File scripts\build-gpu-launchers.ps1 -CudaArch sm_120
# The launcher DLL is loaded by cuda_backend.rs via LoadLibraryW/GetProcAddress.
param(
    [string]$CudaArch = "sm_120",
    [string]$OutDir = "",
    [string]$Vcvars = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $root "target\gpu-launchers"
}
$src = Join-Path $root "crates\bitinf-engine\cuda\kernels.cu"
if (-not (Test-Path $src)) {
    throw "missing CUDA source: $src"
}
if ([string]::IsNullOrWhiteSpace($Vcvars)) {
    $candidates = @(
        "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    )
    $Vcvars = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}
if ([string]::IsNullOrWhiteSpace($Vcvars) -or -not (Test-Path $Vcvars)) {
    throw "vcvars64.bat not found; pass -Vcvars <path>"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$launcher = Join-Path $OutDir "bitinf_cuda_launch.dll"
$ptx = Join-Path $OutDir "kernels.ptx"
$cubin = Join-Path $OutDir "kernels.cubin"
$def = Join-Path $OutDir "bitinf_cuda_launch.def"
$exports = @(
    "LIBRARY bitinf_cuda_launch",
    "EXPORTS",
    "    bi_cuda_load_module",
    "    bi_cuda_unload_module",
    "    bi_cuda_gemv_f32",
    "    bi_cuda_gemv_quant_raw",
    "    bi_cuda_raw_upload",
    "    bi_cuda_raw_free",
    "    bi_cuda_gemv_quant_raw_device",
    "    bi_cuda_expert_fused_batch",
    "    bi_cuda_expert_grouped_batch",
    "    bi_cuda_gemv_f32_device",
    "    bi_cuda_matmul_f32",
    "    bi_cuda_softmax_f32",
    "    bi_cuda_attention_f32",
    "    bi_cuda_rms_norm_f32",
    "    bi_cuda_gdn_update",
    "    bi_cuda_gemv_f32_dual_device",
    "    bi_cuda_gemv_f32_quad_device",
    "    bi_cuda_gemv_f32_multi_device",
    "    bi_cuda_gdn_update_device",
    "    bi_cuda_gdn_state_download",
    "    bi_cuda_gemv_f32_quad_device_out",
    "    bi_cuda_gemv_f32_device_input",
    "    bi_cuda_gdn_step_device",
    "    bi_cuda_device_download",
    "    bi_cuda_device_upload",
    "    bi_cuda_hc_read_f32",
    "    bi_cuda_moe_route_device",
    "    bi_cuda_moe_step_device",
    "    bi_cuda_moe_topk_device",
    "    bi_cuda_moe_step_device_indirect",
    "    bi_cuda_attn_decode_step",
    "    bi_cuda_device_copy"
)
Set-Content -Path $def -Value $exports -Encoding ASCII
$commands = @(
    "call `"$Vcvars`"",
    "nvcc -arch=$CudaArch -O2 -shared -Xcompiler /MD -Xlinker /DEF:`"$def`" `"$src`" -lcuda -o `"$launcher`"",
    "nvcc -arch=$CudaArch -O2 -ptx `"$src`" -o `"$ptx`"",
    "nvcc -arch=$CudaArch -O2 -cubin `"$src`" -o `"$cubin`""
)
# Do not write a temporary ASCII .cmd file: repository paths may contain
# non-ASCII characters. Pass the command line directly to cmd.exe so Windows
# keeps the Unicode path intact.
$command = ($commands -join " && ")
& cmd.exe /d /s /c $command
if ($LASTEXITCODE -ne 0) {
    throw "CUDA launcher build failed with exit code $LASTEXITCODE"
}
foreach ($file in @($launcher, $ptx, $cubin, $def)) {
    if (-not (Test-Path $file) -or (Get-Item $file).Length -eq 0) {
        throw "missing CUDA build output: $file"
    }
}
Write-Host "built CUDA launcher artifacts in $OutDir"
Write-Host "BITINF_CUDA_LAUNCHER=$launcher"
Write-Host "BITINF_CUDA_MODULE=$cubin"
