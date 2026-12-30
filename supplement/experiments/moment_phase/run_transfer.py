"""Generate isolated paired DXIL and SPIR-V study hosts, keeping production sources unchanged."""
from pathlib import Path
import sys, shutil, subprocess, os
here = Path(__file__).resolve().parent
supp = here.parents[1]
root, vcvars, includes, dxc = [Path(x).resolve() for x in sys.argv[1:5]]
assets = Path(sys.argv[5]).resolve() if len(sys.argv)>5 else None
host = root/'d3d12_demo'
host.mkdir(parents=True,exist_ok=False)
for file in ['build.bat','main.cpp','study_scenes.h','compile_vk.py','build_vk.bat']:
    shutil.copy2(supp/'d3d12_demo'/file,host/file)
shutil.copytree(supp/'shaders',root/'shaders')
def rep(old,new):
    global s
    if s.count(old)!=1:
        raise ValueError(old)
    s=s.replace(old,new)
shader=root/'shaders/ewa_sampling.hlsl'
s=shader.read_text()
rep('struct EwaPlan {',(here/'residual.hlsl').read_text()+'\nstruct EwaPlan {')
rep('    plan.var1D = var1D;', '''    if (uStudy >= 11.0f)
        var1D = PhaseResidual(uv,eMax,plan.effLod,mipScale,lamMax,var1D,uStudy-10.0f);
    plan.var1D = var1D;''')
shader.write_text(s)
s=(supp/'d3d12_demo/scenes_s2_s5.h').read_text()
rep('const int methods = compare ? 10 : 2;', 'const int methods = 5;')
rep('const bool tile = method == 1 || method == 2;', 'const bool tile = false;')
rep('const bool adaptive = method >= 3;', 'const bool adaptive = false;')
rep('"baseline","tile","hist","a32","a48"', '"baseline","exact","compact","mean","gated"')
rep('levels[method], 0','0, 0')
rep('DrawWithMasks(psoP1, rtvOut, &rtvMrt, nullptr, 1, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f);',
    'DrawWithMasks(psoP1, rtvOut, &rtvMrt, nullptr, 1, 0,0,0,0,1,0,0,method ? 10.0f+method : 0.0f);')
s=s[:s.index('        if (frame || compare) {')]+s[s.index('        reference(8, 0);'):]
rep('{"linear_lod", 1, 0, 0, 1, false},', '{"exact_p1",1,0,0,11,false},{"compact_p1",1,0,0,12,false},{"mean_p1",1,0,0,13,false},{"gated_p1",1,0,0,14,false},')
(host/'scenes_s2_s5.h').write_text(s)
s=(supp/'d3d12_demo/vk_study.cpp').read_text()
rep('auto objects = [&](bool second)', 'int phaseMode = 0; auto objects = [&](bool second)')
rep('        bind(isMask ?', '        if (!second && !isMask && phaseMode) c[7] = 10.f + phaseMode;\n        bind(isMask ?')
rep('"baseline", "tile", "hist", "a32",  "a48"', '"baseline", "exact", "compact", "mean", "gated"')
rep('cycle == 52 ? 1 : 10','cycle == 52 ? 1 : 5')
rep('(slot + cycle) % 10','(slot + cycle) % 5')
rep('bool tile = method == 1 || method == 2;', 'bool tile = false; phaseMode = method == 10 ? 0 : method;')
rep('method == 0 ? "PsStencilClassify"', 'method < 5 ? "PsStencilClassify"')
rep('levelsT[method], 0','0, 0')
rep('if (!method)\n            save("p1.f16",', 'save(method ? string(names[method])+"_p1.f16" : "p1.f16",')
(host/'vk_study.cpp').write_text(s)
if os.environ.get('CESAA_SPECIALIZED') in ('1','fast','split','sweep'):
    from specialize import specialize
    specialize(root,host)
env={k:v for k,v in os.environ.items() if not k.startswith('CESAA_')}
env.update(CESAA_COMPARE='1', CESAA_CAPTURE=str(root/'capture'))
if len(sys.argv)>5 and sys.argv[5]=='braids':
    env['CESAA_BRAIDS']='1'
elif assets:
    env['CESAA_MARK_POSES']=str(assets)
batch=root/'study.bat'
batch.write_text('@echo off\ncall "'+str(vcvars)+'" >nul || exit /b 1\ncall "'+str(host/'build.bat')+'" "'+str(root/'out')+'" || exit /b 1\ncall "'+str(host/'build_vk.bat')+'" "'+env['CESAA_CAPTURE']+'" "'+str(includes)+'" "'+str(dxc)+'"\n')
if os.environ.get('CESAA_GENERATE_ONLY') != '1':
    subprocess.run([str(batch)],env=env,check=True)
