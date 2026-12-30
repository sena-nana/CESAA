"""Runtime alpha-probe ablation using isolated supplement hosts."""
from pathlib import Path
import os,sys,runpy,subprocess
root=Path(sys.argv[1]).resolve()
args=sys.argv[:]
os.environ['CESAA_SPECIALIZED']='fast'
previous_generate = os.environ.get('CESAA_GENERATE_ONLY')
os.environ['CESAA_GENERATE_ONLY']='1'
try:
 runpy.run_path(str(Path(__file__).with_name('run_transfer.py')),run_name='__main__')
finally:
 if previous_generate is None:
  os.environ.pop('CESAA_GENERATE_ONLY',None)
 else:
  os.environ['CESAA_GENERATE_ONLY']=previous_generate
p=root/'shaders/ewa_sampling.hlsl'
s=p.read_text().replace('float2 duvdy) {','float2 duvdy, float probeAlpha = 1.0f) {')
s=s.replace('    float2 pos = uv*uTexelDims;','    float savedVariance = var1D;\n    float2 pos = uv*uTexelDims;')
s=s.replace('    plan.var1D = var1D;',"""#if PHASE_MODE == 12
    if (probeAlpha < 0.5f) var1D = savedVariance;
#elif PHASE_MODE == 13
    if (probeAlpha < 0.9f) var1D = savedVariance;
#elif PHASE_MODE == 14
    if (probeAlpha < 0.9f) var1D = savedVariance;
    else var1D = savedVariance + min(probeAlpha,0.0f);
#endif
    plan.var1D = var1D;""")
if os.environ.get('ALPHA_POSITIVE') == '1':
 s=s.replace('if (probeAlpha < 0.5f)', 'if (ellRaw > 0.0f && probeAlpha < 0.5f)')
 s=s.replace('if (probeAlpha < 0.9f)', 'if (ellRaw > 0.0f && probeAlpha < 0.9f)')
p.write_text(s)
p=root/'d3d12_demo/scenes_s2_s5.h'
s=p.read_text()
old='    EwaPlan plan = BuildEwaPlan(uv, duvdx, duvdy);'
new="""#if PHASE_MODE >= 12
    float alphaProbe = tColor.SampleLevel(sLin,clamp(uv,uIslandBounds.xy,uIslandBounds.zw),0).a*uTint.a;
    EwaPlan plan = BuildEwaPlan(uv,duvdx,duvdy,alphaProbe);
#else
    EwaPlan plan = BuildEwaPlan(uv,duvdx,duvdy);
#endif"""
# C++ string literal lines
assert old in s
s=s.replace(old, new.replace('\n','\\n"\n        "'))
for i,(oldmode,newmode) in enumerate(zip([2,3,4,5],[3,12,13,14]),1):
 old=f'auto phase{i} = CompileSrc("#define PHASE_MODE {oldmode}\\n'
 assert old in s
 s=s.replace(old,f'auto phase{i} = CompileSrc("#define PHASE_MODE {newmode}\\n')
p.write_text(s)
p=root/'d3d12_demo/compile_vk.py'
s=p.read_text()
for i,(oldmode,newmode) in enumerate(zip([2,3,4,5],[3,12,13,14]),1):
 old=f'compile_entries("phase{i}", "#define PHASE_MODE {oldmode}\\n'
 assert old in s
 s=s.replace(old,f'compile_entries("phase{i}", "#define PHASE_MODE {newmode}\\n')
p.write_text(s)
env={k:v for k,v in os.environ.items() if not k.startswith('CESAA_')}
env.update(CESAA_COMPARE='1',CESAA_CAPTURE=str(root/'capture'))
if len(args)>5 and args[5]=='braids': env['CESAA_BRAIDS']='1'
elif len(args)>5:
 env['CESAA_MARK_POSES']=str(Path(args[5]).resolve())
subprocess.run([str(root/'study.bat')],env=env,check=True)
