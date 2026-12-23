# SPDX-License-Identifier: MIT OR Apache-2.0
# Rebuilds the SPIR-V and DXIL the tests read from Data/Base/Shaders/Tests,
# from the HLSL (and, for the mesh stages, GLSL) beside them: glslang for
# SPIR-V, Vulkan 1.2; the Windows SDK's dxc for DXIL: shader model 6.5,
# which Direct3D 12 needs for task and mesh stages and to trace rays, 6.4 for a
# vertex stage that gives a shading rate, and a 6.0 compute stage the pipeline
# cache test makes without compiling. Direct3D 11 and 12 compile the rest of the
# HLSL themselves at run time; the shading rate tests' others, which only
# Direct3D 12 runs, are HLSL alone.
param(
    [string]$Glslang = 'C:\Tools\RenderDoc\plugins\spirv\glslangValidator.exe',
    [string]$Dxc = (Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\dxc.exe" | Sort-Object FullName | Select-Object -Last 1).FullName
)
$ErrorActionPreference = 'Stop'
$tests = Join-Path $PSScriptRoot '..\..\Data\Base\Shaders\Tests'

# HLSL to SPIR-V: name, stage. A texture slot is a combined image sampler.
$hlslToSpirv = @(
    @('fill', 'comp'), @('scale', 'comp'), @('arguments', 'comp'), @('ramp', 'comp'), @('texel', 'comp'), @('ray-instances', 'comp'),
    @('position-vertex', 'vert'), @('fullscreen-vertex', 'vert'), @('white-pixel', 'frag'),
    @('count-pixel', 'frag'), @('bindless-pixel', 'frag')
)
# GLSL to SPIR-V: glslang reads no HLSL task or mesh stage.
$glslToSpirv = @(@('columns-mesh', 'mesh'), @('columns-task', 'task'), @('columns-mesh-task', 'mesh'))
# HLSL to DXIL: name, profile.
$hlslToDxil = @(@('columns-mesh', 'ms_6_5'), @('columns-task', 'as_6_5'), @('columns-mesh-task', 'ms_6_5'), @('white-pixel', 'ps_6_5'),
    @('rated-vertex', 'vs_6_4'), @('count-pixel', 'ps_6_4'), @('fill', 'cs_6_0'),
    @('ray-query', 'cs_6_5'), @('ray-query-pixel', 'ps_6_5'), @('fullscreen-vertex', 'vs_6_5'))

function Invoke-Compiler([string]$tool, [string[]]$arguments) {
    & $tool @arguments | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "$tool failed: $arguments" }
}

foreach ($shader in $hlslToSpirv) {
    $source = Join-Path $tests "$($shader[0]).hlsl"
    $sampled = if ($shader[0] -eq 'texel') { @('--auto-sampled-textures') } else { @() }
    Invoke-Compiler $Glslang (@('--quiet', '-D', '-D__spirv__') + $sampled + @('-V', '--target-env', 'vulkan1.2', '-S', $shader[1], '-e', 'main', $source, '-o', (Join-Path $tests "$($shader[0]).spv")))
}
foreach ($shader in $glslToSpirv) {
    $source = Join-Path $tests "$($shader[0]).glsl"
    Invoke-Compiler $Glslang @('--quiet', '-V', '--target-env', 'vulkan1.2', '-S', $shader[1], $source, '-o', (Join-Path $tests "$($shader[0]).spv"))
}
foreach ($shader in $hlslToDxil) {
    $source = Join-Path $tests "$($shader[0]).hlsl"
    Invoke-Compiler $Dxc @('-nologo', '-T', $shader[1], '-E', 'main', '-O3', $source, '-Fo', (Join-Path $tests "$($shader[0]).dxil"))
}
Write-Output "compiled $($hlslToSpirv.Count + $glslToSpirv.Count) SPIR-V and $($hlslToDxil.Count) DXIL shaders into $tests"
