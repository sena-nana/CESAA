// Modes 1..4 are restricted to the isolated Pass 1 draw.
float PhaseResidual(float2 uv, float2 axis, float lod, float scale,
                    float major, float oldVariance, float mode) {
    float level = floor(lod);
    float f = frac(lod);
    float h = exp2(level);
    float2 xy = uv * uTexelDims;
    float2 t = frac(xy / h - 0.5f);
    float2 u = frac(xy / (2.0f*h) - 0.5f);
    float2 v = t*(1.0f-t);
    float2 w = u*(1.0f-u);
    float2 a = axis*axis;
    float m;
    if (mode == 1.0f) {
        float h1 = exp2(level+1.0f);
        float2 q = frac(uv*(uTexelDims/h1)-0.5f);
        float2 p = frac(uv*(uTexelDims/h)-0.5f);
        m = lerp(dot(a,(h*h-1.0f)/27.0f + p*(1.0f-p)*h*h),
                 dot(a,(h1*h1-1.0f)/27.0f + q*(1.0f-q)*h1*h1),f);
    } else if (mode == 3.0f) {
        m = (1.0f/27.0f+1.0f/6.0f)*(1.0f+3.0f*f)*h*h-1.0f/27.0f;
    } else {
        m = h*h*((1.0f+3.0f*f)/27.0f+dot(a,lerp(v,4.0f*w,f)))-1.0f/27.0f;
    }
    float result = max(major + kSigmaR*kSigmaR - m,0.0f)/(scale*scale);
    if (mode == 4.0f && ((oldVariance > kTauV) != (result > kTauV)
        || (oldVariance > kTau3Tap*kTau3Tap) != (result > kTau3Tap*kTau3Tap)))
        return oldVariance;
    return result;
}
