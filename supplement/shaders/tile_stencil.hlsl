// MIT. Materialize the compute selection into hardware stencil.
Texture2D<uint> selected : register(t0);
void PsTile(float4 pos : SV_Position) {
    if (!selected.Load(int3(int2(pos.xy), 0))) discard;
}
