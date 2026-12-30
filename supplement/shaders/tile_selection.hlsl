// MIT. Concatenated with stencil_classify.hlsl by the study host.
RWTexture2D<uint> selected : register(u0);
groupshared uint budget;
groupshared uint keys[256];
#ifdef CESAA_CONTEXT_STUDY
groupshared float contextScores[256];
#endif

#ifdef CESAA_CONTEXT_STUDY
float ContextScore(int2 p, bool old) {
    float4 c=LoadClamped(tPass1Color,p,uViewportDims); float f[27];
    f[0]=old?1.0f:0.0f; f[1]=c.a; f[2]=c.r; f[3]=c.g; f[4]=c.b;
    // Python offsets are (dy, dx), whereas int2 uses (x, y).
    int2 ds[6]={int2(1,0),int2(2,0),int2(0,1),int2(0,2),int2(1,1),int2(-1,1)};
    int j=5;
    [unroll] for(int z=0;z<6;++z){float4 q=LoadClamped(tPass1Color,p+ds[z],uViewportDims);
      f[j++]=max(max(abs(q.r-c.r),abs(q.g-c.g)),max(abs(q.b-c.b),abs(q.a-c.a))); f[j++]=abs(q.a-c.a);}
    [unroll] for(int rad=1;rad<=3;++rad){float4 q=LoadClamped(tPass1Color,p-int2(0,rad),uViewportDims);
      float4 r=LoadClamped(tPass1Color,p+int2(0,rad),uViewportDims);
      float4 u=LoadClamped(tPass1Color,p-int2(rad,0),uViewportDims);
      float4 d=LoadClamped(tPass1Color,p+int2(rad,0),uViewportDims);
      float4 curve=max(abs(q+r-2*c),abs(u+d-2*c));
      f[j++]=max(max(curve.r,curve.g),max(curve.b,curve.a));
      f[j++]=max(abs(q.a+r.a-2*c.a),abs(u.a+d.a-2*c.a));}
    float sum=0,sum2=0,mn=1e9,mx=-1e9;
    [unroll] for(int dy=-2;dy<=2;++dy) [unroll] for(int dx=-2;dx<=2;++dx){if(dx==0&&dy==0)continue;
      float4 q=LoadClamped(tPass1Color,p+int2(dx,dy),uViewportDims);float y=dot(q.rgb,float3(.2126,.7152,.0722));
      sum+=y;sum2+=y*y;mn=min(mn,y);mx=max(mx,y);}
    f[23]=sum/24.0f;f[24]=sqrt(max(sum2/24.0f-f[23]*f[23],0));f[25]=mx;f[26]=mn;
    [unroll] for(int k=0;k<27;++k) f[k]=clamp(round(f[k]*256.0f),-511.0f,511.0f)/256.0f;
    return GainContext(f);
}
#endif


float4 PerceptualTap(int2 p) {
    float4 c = LoadClamped(tPass1Color, p, uViewportDims);
    return float4(sqrt(max(c.rgb, 0)), c.a);
}

uint TileScore(int2 p, bool keep) {
    float4 c = PerceptualTap(p);
    float4 l = PerceptualTap(p - int2(1,0)), r = PerceptualTap(p + int2(1,0));
    float4 u = PerceptualTap(p - int2(0,1)), d = PerceptualTap(p + int2(0,1));
    precise float3 curve = max(abs(l.rgb + r.rgb - 2*c.rgb), abs(u.rgb + d.rgb - 2*c.rgb));
    float halo = max(max(abs(l.a-c.a), abs(r.a-c.a)), max(abs(u.a-c.a), abs(d.a-c.a)));
    float score = max(max(curve.x, curve.y), max(curve.z, halo));
    return (uint)round(score * 1024) + (keep ? 64 : 0);
}

// Direct adaptive importance threshold reuses the original classification
// intermediates. uCropOriginPx.x carries T for this study-only entry point.
void PsAdaptive(float4 pos : SV_Position) {
    int2 p = int2(pos.xy);
#ifdef CESAA_CONTEXT_STUDY
    bool old=ClassifyPixel(p);
    if(ContextScore(p,old)<=0) discard;
#elif defined(CESAA_GAIN_STUDY)
    bool old = ClassifyPixel(p);
    float4 c = LoadClamped(tPass1Color, p, uViewportDims);
    float4 l = LoadClamped(tPass1Color, p-int2(1,0), uViewportDims);
    float4 r = LoadClamped(tPass1Color, p+int2(1,0), uViewportDims);
    float4 u = LoadClamped(tPass1Color, p-int2(0,1), uViewportDims);
    float4 d = LoadClamped(tPass1Color, p+int2(0,1), uViewportDims);
    float4 edge = max(max(abs(l-c),abs(r-c)),max(abs(u-c),abs(d-c)));
    float4 curve = max(abs(l+r-2*c),abs(u+d-2*c));
    float gain = Gain(old ? 1.0f : 0.0f,c,edge,curve);
    int mode = uCropOriginPx.x;
    float threshold = mode == 32 ? 0.0f : mode == 48 ? .001f :
                      mode == 64 ? .005f : mode == 80 ? .02f :
                      mode == 96 ? .1f : .005f;
    bool take = gain > threshold;
    if (mode == 128) take = old || take;
    if (mode == 192) take = old && take;
    if (!take) discard;
#elif defined(CESAA_INITIAL_SCORE)
    uint q = TileScore(p, ClassifyPixel(p));
    float alpha = saturate(tPass1Color.Load(int3(p,0)).a);
    uint threshold = uCropOriginPx.x + (uint)round(16 * alpha);
#else
    float importance;
    bool old = ClassifyPixel(p, importance);
    uint q = (uint)round(importance * 1024) + (old ? 64 : 0);
    uint threshold = uCropOriginPx.x;
#endif
#if !defined(CESAA_GAIN_STUDY) && !defined(CESAA_CONTEXT_STUDY)
    if (q < threshold) discard;
#endif
}

// Full 16x16 tiles only. Context ties favor later raster lanes, matching
// stable ascending argsort followed by the last K entries in Python.
[numthreads(16,16,1)]
void CsTile(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    int2 p = int2(tid.xy);
    if (lane == 0) budget = 0;
    GroupMemoryBarrierWithGroupSync();
    bool keep = ClassifyPixel(p);
    if (keep) InterlockedAdd(budget, 1);
    GroupMemoryBarrierWithGroupSync();
    if (budget == 0 || budget == 256) {
        selected[p] = keep ? 1 : 0;
        return;
    }
#ifdef CESAA_CONTEXT_STUDY
    float score = ContextScore(p, keep);
    contextScores[lane] = score;
    GroupMemoryBarrierWithGroupSync();
    uint rank = 0;
    [loop] for (uint i = 0; i < 256; ++i)
        rank += contextScores[i] > score || (contextScores[i] == score && i > lane) ? 1 : 0;
#else
    uint q = TileScore(p, keep);
    uint key = (q << 8) | (255 - lane);
    keys[lane] = key;
    GroupMemoryBarrierWithGroupSync();
    uint rank = 0;
    [unroll(256)]
    for (uint i = 0; i < 256; ++i) rank += keys[i] > key ? 1 : 0;
#endif
    selected[p] = rank < budget ? 1 : 0;
}

// Exact parallel selection. Count hits in descending bins, locate the
// crossing bin, then rank only its compacted keys. Atomic insertion order
// cannot affect comparisons because every key has a unique raster suffix.
groupshared uint counts[32];
groupshared uint crossing;
groupshared uint higher;
groupshared uint used;
[numthreads(16,16,1)]
void CsHistogram(uint3 tid : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    int2 p = int2(tid.xy);
    if (lane < 32) counts[lane] = 0;
    if (lane == 0) { budget = 0; used = 0; }
    GroupMemoryBarrierWithGroupSync();
    bool keep = ClassifyPixel(p);
    uint hits = WaveActiveCountBits(keep);
    if (WaveIsFirstLane()) InterlockedAdd(budget, hits);
    GroupMemoryBarrierWithGroupSync();
    if (budget == 0 || budget == 256) {
        selected[p] = keep ? 1 : 0;
        return;
    }
#ifdef CESAA_CONTEXT_STUDY
    float score = ContextScore(p, keep);
    contextScores[lane] = score;
    uint bits = asuint(score);
    uint ordered = bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    uint bin = 31 - (ordered >> 27);
#else
    uint q = TileScore(p, keep);
    uint bin = 31 - min(q >> 3, 31u);
#endif
    InterlockedAdd(counts[bin], 1);
    GroupMemoryBarrierWithGroupSync();
    if (lane < 32) {
        uint above = 0;
        [unroll] for (uint j = 0; j < 32; ++j) above += j < lane ? counts[j] : 0;
        if (above < budget && above + counts[lane] >= budget) {
            crossing = lane;
            higher = above;
        }
    }
    GroupMemoryBarrierWithGroupSync();
#ifdef CESAA_CONTEXT_STUDY
    uint key = lane;
#else
    uint key = (q << 8) | (255 - lane);
#endif
    if (bin == crossing) {
        uint slot;
        InterlockedAdd(used, 1, slot);
        keys[slot] = key;
    }
    GroupMemoryBarrierWithGroupSync();
    bool take = bin < crossing;
    if (bin == crossing) {
        uint rank = higher;
        [loop] for (uint i = 0; i < used; ++i) {
#ifdef CESAA_CONTEXT_STUDY
            uint other = keys[i];
            rank += contextScores[other] > score || (contextScores[other] == score && other > lane) ? 1 : 0;
#else
            rank += keys[i] > key ? 1 : 0;
#endif
        }
        take = rank < budget;
    }
    selected[p] = take ? 1 : 0;
}
