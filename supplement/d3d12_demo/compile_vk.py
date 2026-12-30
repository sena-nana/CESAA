"""Compile the capture's shared HLSL to SPIR-V with standalone DXC."""
from pathlib import Path
import os
import re
import subprocess
import sys

root, dxc = map(Path, sys.argv[1:])
shaders = Path(__file__).resolve().parent.parent / "shaders"
out = root / "spv"
out.mkdir(exist_ok=True)


def compile_entries(name, source, entries):
    path = out / (name + ".hlsl")
    def push(match):
        body = match.group(1)
        fields = re.findall(r"\b(?:float|int)\d?\s+(u\w+)\s*;", body)
        return ("struct Constants {" + body + "};\n[[vk::push_constant]] Constants pc;\n"
                + "".join(f"#define {k} pc.{k}\n" for k in fields))
    source = re.sub(r"\[\[vk::push_constant\]\] cbuffer \w+ \{(.*?)\};", push, source, flags=re.S)
    path.write_text(source)
    for entry in entries.split():
        stage = entry[:2].lower()
        subprocess.run([dxc, "-spirv", "-fspv-target-env=vulkan1.3", "-fvk-s-shift", "4", "0",
                        "-fvk-u-shift", "5", "0", "-HV", "2021", "-O3", "-T", stage+"_6_6",
                        "-E", entry, path, "-Fo", out / (entry+".spv")], check=True)


mesh = (root/"mesh.hlsl").read_text()
blocks = re.findall(r"cbuffer \w+ : register\(b\d\) \{(.*?)\};", mesh, re.S)
assert len(blocks) == 2
mesh = re.sub(r"cbuffer \w+ : register\(b\d\) \{.*?\};", "", mesh, flags=re.S)
mesh = "[[vk::push_constant]] cbuffer Params {\n" + "\n".join(blocks) + "\n};\n" + mesh
compile_entries("mesh", mesh, "VsExt VsExtMsaa PsExtP1 PsExtMsaaP2 PsExtMask")
score = (shaders/"stencil_classify.hlsl").read_text().replace(
    "cbuffer ClassifyParams : register(b0)", "[[vk::push_constant]] cbuffer ClassifyParams")
score += "\n" + (shaders/"tile_selection.hlsl").read_text()
score = score.replace("RWTexture2D<uint>", '[[vk::image_format("r8ui")]] RWTexture2D<uint>')
if os.environ.get("CESAA_INITIAL_SCORE"):
    score = "#define CESAA_INITIAL_SCORE 1\n" + score
if os.environ.get("CESAA_CONTEXT_STUDY"):
    score = "#define CESAA_CONTEXT_STUDY 1\n" + (shaders/"context_gain.hlsl").read_text() + "\n" + score
if os.environ.get("CESAA_GAIN_STUDY"):
    score = "#define CESAA_GAIN_STUDY 1\n" + (shaders/"gain_tree.hlsl").read_text() + "\n" + score
compile_entries("score", score, "PsStencilClassify PsAdaptive CsTile CsHistogram")
compile_entries("tile", (shaders/"tile_stencil.hlsl").read_text()+"\nvoid PsFull() {}\n", "PsTile PsFull")
resolve = (shaders/"sparse_resolve.hlsl").read_text()
resolve = resolve[resolve.index("cbuffer SparseMsaaSeedParams"):]
resolve = resolve[:resolve.index("};")+2] + "\n" + resolve[resolve.index("float4 PsSparseMsaaSeedClear"):]
resolve = resolve.replace("cbuffer SparseMsaaSeedParams : register(b2)",
                          "[[vk::push_constant]] cbuffer SparseMsaaSeedParams")
resolve += """
float4 VsScreen(uint i : SV_VertexID) : SV_Position {
    return float4(float2((i<<1)&2,i&2)*float2(2,-2)+float2(-1,1),0,1);
}
uint PsBits(float4 pos : SV_Position) : SV_Target0 {
    return tCropMsaaColor.Load(int2(pos.xy),0).a >= -0.5 ? 1 : 0;
}
"""
compile_entries("resolve", resolve, "VsScreen PsSparseMsaaSeedClear PsSparseMsaaFusedResolve PsBits")
