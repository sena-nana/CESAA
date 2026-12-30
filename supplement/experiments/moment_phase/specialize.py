"""Specialize Pass 1 at compile time, leaving the baseline EWA source intact."""
import os

# Names in captures are shared with the existing scoring tool.
variants = [('exact',2,0.04), ('compact',2,0.08), ('mean',2,0.12), ('gated',0,0.12)]


split = os.environ.get('CESAA_SPECIALIZED') == 'split'
fast = os.environ.get('CESAA_SPECIALIZED') in ('fast', 'sweep') or split
if fast:
    variants = [('exact',2,0.04), ('compact',3,0.04), ('mean',4,0.04), ('gated',5,0.04)]


def specialize(root, host):
    path = root/'shaders/ewa_sampling.hlsl'
    s = path.read_text()
    s = s.replace('if (uStudy >= 11.0f)', 'if (PHASE_MODE == 2)').replace('uStudy-10.0f','2.0f')
    s = s.replace('static const float kTauV       = 0.04f;', '''#ifndef PHASE_MODE
#define PHASE_MODE 0
#define PHASE_TAU 0.04f
#endif
static const float kTauV = PHASE_TAU;''')
    s = s.replace('        float sigma1D =', '''#if PHASE_MODE == 2
        float w1 = exp(-0.5f / min(var1D, kSigmaMax1D*kSigmaMax1D));
#else
        float sigma1D =''').replace('        float w2 = w1', '        #endif\n        float w2 = w1')
    s = s.replace('plan.wide = (sigma1D > kTau3Tap);','plan.wide = (var1D > kTau3Tap*kTau3Tap);')
    assert '#ifndef PHASE_MODE' in s and 'uStudy >= 11' not in s
    # Keep the original wide predicate in both baseline controls.
    s=s.replace('        plan.wide = (var1D > kTau3Tap*kTau3Tap);','''#if PHASE_MODE == 2
        plan.wide = (var1D > kTau3Tap*kTau3Tap);
#else
        plan.wide = (sigma1D > kTau3Tap);
#endif''')
    if fast:
        s=s.replace('PHASE_MODE == 2','PHASE_MODE >= 2')
        s=s.replace('    if (PHASE_MODE >= 2)', """#if PHASE_MODE >= 3
    float2 pos = uv*uTexelDims;
    float2 a2 = eMax*eMax;
    float moment;
    [branch] if (ellRaw == 0.0f) {
        float2 t = frac(pos-0.5f);
        moment = dot(a2,t*(1.0f-t));
    } else {
#if PHASE_MODE == 4
        // Average over phase only when minification uses higher mip levels.
        moment = (1.0f/27.0f+1.0f/6.0f)*(1.0f+3.0f*frac(plan.effLod))*exp2(2.0f*floor(plan.effLod))-1.0f/27.0f;
#else
        float h = exp2(floor(plan.effLod));
        float f = frac(plan.effLod);
        float2 t = frac(pos/h-0.5f);
        float2 u = frac(pos/(2.0f*h)-0.5f);
        moment = h*h*((1.0f+3.0f*f)/27.0f+dot(a2,lerp(t*(1.0f-t),4.0f*u*(1.0f-u),f)))-1.0f/27.0f;
#endif
    }
    var1D = max(lamMax+r2-moment,0.0f)/(mipScale*mipScale);
#if PHASE_MODE == 5
    // For sigma <= 0.75 the outer pair at distance three is already absent.
    // Suppress only the pair at distance two if w2/w1 < exp(-12).
    // Implemented below via its normalized offset.
#endif
#elif PHASE_MODE == 2
    if (PHASE_MODE == 2)""").replace('    plan.var1D = var1D;', '#endif\n    plan.var1D = var1D;')
        s=s.replace('        float w2 = w1 * w1 * w1 * w1;', """        float w2 = w1 * w1 * w1 * w1;
#if PHASE_MODE == 5
        if (var1D < 0.125f) w2 = 0.0f;
#endif""")
    if split:
        # Match mode 3 arithmetic on both sides of the raw LOD partition.
        variants[:] = [('full',3,0.04), ('zero',6,0.04), ('higher',7,0.04), ('weight',8,0.04)]
        s = s.replace('#if PHASE_MODE >= 3', '''#if PHASE_MODE == 8
    // Baseline variance with the same weight arithmetic as the treatment.
#elif PHASE_MODE >= 3
#if PHASE_MODE == 6
    if (ellRaw == 0.0f) {
#elif PHASE_MODE == 7
    if (ellRaw > 0.0f) {
#else
    {
#endif''').replace('#elif PHASE_MODE == 2', '    }\n#elif PHASE_MODE == 2')
        assert s.count('#if PHASE_MODE == 6') == 1
    if os.environ.get('CESAA_SPECIALIZED') == 'sweep':
        variants[:] = [('full',3,0.04), ('low',9,0.04), ('mid',10,0.04), ('high',11,0.04)]
        marker = '    float2 pos = uv*uTexelDims;'
        inject = '''    bool applyMoment =
#if PHASE_MODE == 9
        (ellRaw > 0.0f && ellRaw <= 0.5f);
#elif PHASE_MODE == 10
        (ellRaw > 0.5f && ellRaw <= 1.0f);
#elif PHASE_MODE == 11
        (ellRaw > 1.0f);
#else
        true;
#endif
    float oldVariance = var1D;
    float2 pos = uv*uTexelDims;'''
        assert marker in s
        s = s.replace(marker, inject)
        s = s.replace('    var1D = max(lamMax+r2-moment,0.0f)/(mipScale*mipScale);',
                      '    float correctedVariance = max(lamMax+r2-moment,0.0f)/(mipScale*mipScale);\n    var1D = applyMoment ? correctedVariance : oldVariance;')
        assert 'bool applyMoment' in s and 'ellRaw > 1.0f' in s
    path.write_text(s)
    path = host/'scenes_s2_s5.h'
    s = path.read_text()
    code, create = [], []
    for i,(name,mode,tau) in enumerate(variants,1):
        defines = f'#define PHASE_MODE {mode}\\n#define PHASE_TAU {tau}f\\n'
        code.append(f'    auto phase{i} = CompileSrc("{defines}" + hostHlsl, L"phase.hlsl", L"PsExtP1", L"ps_6_6");')
        create.append(f'        studyP1[{i}][b] = MakeMeshPso(vsExt, phase{i}, true, eb, false);')
    s=s.replace('    auto vsQuad     =','\n'.join(code)+'\n    ComPtr<ID3D12PipelineState> studyP1[5][3];\n    auto vsQuad     =')
    s=s.replace('        psoP2[b]     =','        studyP1[0][b] = psoP1[b];\n'+'\n'.join(create)+'\n        psoP2[b]     =')
    s=s.replace('DrawWithMasks(psoP1, rtvOut','DrawWithMasks(studyP1[method], rtvOut').replace('method ? 10.0f+method : 0.0f','0.0f')
    # Save actual pre-resolve color using a separate replay of the specialized P1 PSO.
    s=s.replace('DrawWithMasks(test.msaa ? psoP2Msaa : psoTri, target, nullptr, test.msaa ? &ds : nullptr,', '''bool phaseCapture = test.variant >= 11 || std::string(test.name) == "p1";
                auto mrt = RtvAt(1);
                if (phaseCapture) cmdList->ClearRenderTargetView(mrt, clr0, 0, nullptr);
                DrawWithMasks(phaseCapture ? studyP1[test.variant >= 11 ? int(test.variant)-10 : 0] : test.msaa ? psoP2Msaa : psoTri,
                              target, phaseCapture ? &mrt : nullptr, test.msaa ? &ds : nullptr,''').replace('test.mode, test.variant);','test.mode, phaseCapture ? 0.0f : test.variant);')
    assert 'studyP1[0][b]' in s and 'auto phase4' in s and 'bool phaseCapture' in s
    path.write_text(s)
    path=host/'compile_vk.py'
    with path.open('a') as f:
        for i,(name,mode,tau) in enumerate(variants,1):
            f.write(f'\ncompile_entries("phase{i}", "#define PHASE_MODE {mode}\\n#define PHASE_TAU {tau}f\\n" + mesh.replace("PsExtP1","PsVariant{i}"), "PsVariant{i}")\n')
    path=host/'vk_study.cpp'
    s=path.read_text()
    lines=[f'      graphics("v{i}" + to_string(i), "PsVariant{i}", {{F, M}}, i);' for i in range(1,5)]
    s=s.replace('      graphics("p2"','\n'.join(lines)+'\n      graphics("p2"')
    s=s.replace('string(second ? "p2" : "p1")','(second ? string("p2") : phaseMode ? "v"+to_string(phaseMode) : string("p1"))')
    s=s.replace('if (!second && !isMask && phaseMode) c[7] = 10.f + phaseMode;', '')
    assert 'PsVariant4' in s and 'phaseMode ? "v"' in s
    path.write_text(s)
