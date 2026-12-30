"""Replay baseline geometry to export unblended last-visible-fragment moments.

Run from the repository root with a fresh output root and optional 'braids'.
The normal paired images remain separate. These diagnostics are never timing data.
"""
from pathlib import Path
import os
import shutil
import subprocess
import sys

root = Path(sys.argv[1]).resolve()
source = Path('target/phase-fast-sh2').resolve()
host = root/'d3d12_demo'
host.mkdir(parents=True, exist_ok=False)
for name in ('main.cpp','scenes_s2_s5.h','study_scenes.h','build.bat'):
    shutil.copy2(source/'d3d12_demo'/name, host/name)
shutil.copytree(source/'shaders', root/'shaders')
path = root/'shaders/ewa_sampling.hlsl'
s = path.read_text()
assert s.count('struct EwaPlan {') == 1
s = s.replace('struct EwaPlan {', 'struct EwaPlan {\n    float4 diagnostic;\n    float4 geometry;')
s = s.replace('    EwaPlan plan;', '    EwaPlan plan;\n    plan.diagnostic = float4(-1,-1,-1,-1);\n    plan.geometry = float4(-1,-1,-1,-1);')
s = s.replace('    plan.var1D = var1D;', '''    float hDiag = exp2(floor(plan.effLod));
    float fDiag = frac(plan.effLod);
    float2 tDiag = frac(uv*uTexelDims/hDiag-0.5f);
    float2 uDiag = frac(uv*uTexelDims/(2*hDiag)-0.5f);
    float mDiag = hDiag*hDiag*((1+3*fDiag)/27.0f+dot(eMax*eMax,lerp(tDiag*(1-tDiag),4*uDiag*(1-uDiag),fDiag)))-1.0f/27.0f;
    float oldDiag = max(lamMax-vIso,0)/(mipScale*mipScale);
    plan.diagnostic = float4(ellRaw,mDiag,oldDiag,max(lamMax+r2-mDiag,0)/(mipScale*mipScale));
    plan.geometry = float4(eMax,lamMin,lamMax);
    plan.var1D = var1D;''')
path.write_text(s)
path = host/'scenes_s2_s5.h'
s = path.read_text()
anchor = '"float4 PsExtTri(VsOut i) : SV_Target0 {\\n"'
start = s.index(anchor)
end = s.index('"float4 PsExtMsaaP2', start)
block = s[start:end]
block = block.replace('    if (c.a <= 0.0001f) discard; return c;', '''    if (c.a <= 0.0001f) discard; EwaPlan diagnosticPlan = BuildEwaPlan(i.uv,ddx(i.uv),ddy(i.uv)); if (uStudy == 20.0f) return diagnosticPlan.diagnostic; if (uStudy == 21.0f) return diagnosticPlan.geometry; return c;''')
s = s[:start]+block+s[end:]
s = s.replace('DXGI_FORMAT rtFmt = DXGI_FORMAT_R16G16B16A16_FLOAT) {', 'DXGI_FORMAT rtFmt = DXGI_FORMAT_R16G16B16A16_FLOAT, bool diagnostic = false) {')
s = s.replace('pd.BlendState.RenderTarget[0] = MakeRtBlend(eb);', 'pd.BlendState.RenderTarget[0] = MakeRtBlend(eb);\n        if (diagnostic) pd.BlendState.RenderTarget[0].BlendEnable = FALSE;')
s = s.replace('ComPtr<ID3D12PipelineState> psoTri[3],', 'ComPtr<ID3D12PipelineState> psoDiagnostic[3];\n    ComPtr<ID3D12PipelineState> psoTri[3],')
s = s.replace('        psoTri[b]    =', '        psoDiagnostic[b] = MakeMeshPso(vsExt,psTri,false,eb,false,1,DXGI_FORMAT_R16G16B16A16_FLOAT,true);\n        psoTri[b]    =')
start = s.index('            const Study studies[] = {')
end = s.index('            for (const auto& test : studies)',start)
s = s[:start]+'''            const Study studies[] = {
                {"moment_diagnostic",1,0,0,20,false},
                {"geometry_diagnostic",1,0,0,21,false}
            };
'''+s[end:]
needle = 'DrawWithMasks(phaseCapture ? studyP1'
assert needle in s
s = s.replace(needle, 'DrawWithMasks(test.variant >= 20 ? psoDiagnostic : phaseCapture ? studyP1')
s = s.replace('phaseCapture ? 0.0f : test.variant', 'test.variant >= 20 ? test.variant : phaseCapture ? 0.0f : test.variant')
assert 'diagnosticPlan.diagnostic' in s and 'BlendEnable = FALSE' in s
path.write_text(s)
env = {k:v for k,v in os.environ.items() if not k.startswith('CESAA_')}
env.update(CESAA_COMPARE='1', CESAA_CAPTURE=str(root/'capture'))
if len(sys.argv)>2:
    assert sys.argv[2]=='braids'
    env['CESAA_BRAIDS']='1'
subprocess.run([str(host/'build.bat'), str(root/'out')],env=env,check=True)
