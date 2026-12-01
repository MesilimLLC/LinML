#!/usr/bin/env bash
# LinML Test Fixture Fetcher
# Gate C: Generate the deterministic test fixtures (opset 17):
#   model.onnx          MatMul+Add, float32 in and out
#   typed-outputs.onnx  Cast to int64, int32 and float16, one output each
#
# Uses an embedded BCL-only C# generator (minimal protobuf encoding) so there is
# no Python dependency and no NuGet download beyond the .NET SDK itself.
# The generated models are committed under tests/fixtures; this script is the
# reproducible record of how they were built.
#
# Usage: bash scripts/fetch-test-fixture.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
FIXTURE_DIR="$PROJECT_ROOT/tests/fixtures"
MANIFEST="$FIXTURE_DIR/fixture-manifest.json"
TYPED_MANIFEST="$FIXTURE_DIR/typed-outputs-manifest.json"

echo "=== LinML Fixture Setup ==="
echo "Project root: $PROJECT_ROOT"
echo "Fixture dir: $FIXTURE_DIR"
echo ""

# Check if the fixtures already exist
if [ -f "$FIXTURE_DIR/model.onnx" ] && [ -f "$FIXTURE_DIR/typed-outputs.onnx" ]; then
    echo "Fixtures already exist:"
    sha256sum "$FIXTURE_DIR/model.onnx" "$FIXTURE_DIR/typed-outputs.onnx"
    exit 0
fi

command -v dotnet >/dev/null 2>&1 || {
    echo "ERROR: dotnet SDK not found. Run scripts/setup-wsl.sh first." >&2
    exit 1
}

echo "Generating fixture models (opset 17)..."
echo ""

# Create a temporary C# project to generate the ONNX model.
# Pure BCL: hand-rolled protobuf encoding, zero package references.
GEN_DIR="$(mktemp -d)"
trap 'rm -rf "$GEN_DIR"' EXIT

cat > "$GEN_DIR/GenFixture.csproj" << 'EOF'
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net10.0</TargetFramework>
    <Nullable>enable</Nullable>
    <ImplicitUsings>enable</ImplicitUsings>
    <ManagePackageVersionsCentrally>false</ManagePackageVersionsCentrally>
  </PropertyGroup>
</Project>
EOF

cat > "$GEN_DIR/Program.cs" << 'CSEOF'
// LinML fixture generator: emits the test models (opset 17, IR 10) using only
// BCL protobuf encoding. No external packages, no Python.
// model.onnx:         y = x @ weight + bias, weight=I(2x2), bias=[10,20]; float32 [3,2].
// typed-outputs.onnx: x float32 [3,2] cast to int64, int32 and float16 outputs.
using System.Buffers.Binary;
using System.Security.Cryptography;

var fixtureDir = args.Length > 0 ? args[0] : throw new InvalidOperationException("usage: GenFixture <fixture-dir>");

// ONNX TensorProto element types.
const int Float = 1, Int32 = 6, Int64 = 7, Float16 = 10;

var matMulAdd = Concat(
    Msg(1, Node(["x", "weight"], ["mm_out"], "MatMul", "MatMul_0")),
    Msg(1, Node(["mm_out", "bias"], ["y"], "Add", "Add_1")),
    Str(2, "matmul-add-tiny"),
    Msg(5, Tensor("weight", [2, 2], [1, 0, 0, 1])),
    Msg(5, Tensor("bias", [2], [10, 20])),
    Msg(11, ValueInfo("x", [3, 2], Float)),
    Msg(12, ValueInfo("y", [3, 2], Float)));

var typedOutputs = Concat(
    Msg(1, Cast("x", "as_int64", Int64, "Cast_0")),
    Msg(1, Cast("x", "as_int32", Int32, "Cast_1")),
    Msg(1, Cast("x", "as_float16", Float16, "Cast_2")),
    Str(2, "typed-outputs-tiny"),
    Msg(11, ValueInfo("x", [3, 2], Float)),
    Msg(12, ValueInfo("as_int64", [3, 2], Int64)),
    Msg(12, ValueInfo("as_int32", [3, 2], Int32)),
    Msg(12, ValueInfo("as_float16", [3, 2], Float16)));

await Write("model.onnx", matMulAdd);
await Write("typed-outputs.onnx", typedOutputs);

async Task Write(string fileName, byte[] graph)
{
    var model = Concat(
        Varint(1, 10),
        Str(2, "LinML-fixture-gen"),
        Str(3, "1.0"),
        Msg(7, graph),
        Msg(8, Concat(Str(1, ""), Varint(2, 17))));
    var path = Path.Combine(fixtureDir, fileName);
    await File.WriteAllBytesAsync(path, model);
    var sha = Convert.ToHexString(SHA256.HashData(model)).ToLowerInvariant();
    Console.WriteLine($"Wrote {path} ({model.Length} bytes, sha256={sha})");
}

// A Cast node with its integer attribute "to" (AttributeProto: name=1, i=3, type=20; INT=2).
byte[] Cast(string input, string output, int to, string name) => Concat(
    Node([input], [output], "Cast", name),
    Msg(5, Concat(Str(1, "to"), Varint(3, (ulong)to), Varint(20, 2))));

byte[] Node(string[] inputs, string[] outputs, string opType, string name)
{
    var parts = new List<byte[]>();
    foreach (var i in inputs) parts.Add(Str(1, i));
    foreach (var o in outputs) parts.Add(Str(2, o));
    parts.Add(Str(3, name));
    parts.Add(Str(4, opType));
    return Concat([.. parts]);
}

byte[] Tensor(string name, long[] dims, float[] floats)
{
    return Concat(
        PackedVarints(1, dims),
        Varint(2, 1),
        PackedFloats(4, floats),
        Str(8, name));
}

byte[] ValueInfo(string name, long[] dims, int elementType)
{
    var dimMsgs = new List<byte[]>();
    foreach (var d in dims) dimMsgs.Add(Msg(1, Varint(1, (ulong)d)));
    var shape = Msg(2, Concat([.. dimMsgs]));
    var tensorType = Msg(1, Concat(Varint(1, (ulong)elementType), shape));
    return Concat(Str(1, name), Msg(2, tensorType));
}

byte[] Varint(int field, ulong value)
{
    using var ms = new MemoryStream();
    WriteVarint(ms, ((ulong)field << 3) | 0);
    WriteVarint(ms, value);
    return ms.ToArray();
}

byte[] Str(int field, string value)
{
    var utf8 = System.Text.Encoding.UTF8.GetBytes(value);
    return Concat(Tag(field, 2), RawVarint((ulong)utf8.Length), utf8);
}

byte[] Msg(int field, byte[] body) => Concat(Tag(field, 2), RawVarint((ulong)body.Length), body);

byte[] PackedFloats(int field, float[] values)
{
    using var ms = new MemoryStream();
    Span<byte> b = stackalloc byte[4];
    foreach (var v in values)
    {
        BinaryPrimitives.WriteSingleLittleEndian(b, v);
        ms.Write(b);
    }
    return Concat(Tag(field, 2), RawVarint((ulong)ms.Length), ms.ToArray());
}

byte[] PackedVarints(int field, long[] values)
{
    using var ms = new MemoryStream();
    foreach (var v in values) WriteVarint(ms, (ulong)v);
    return Concat(Tag(field, 2), RawVarint((ulong)ms.Length), ms.ToArray());
}

byte[] Tag(int field, int wire) => RawVarint(((ulong)field << 3) | (ulong)wire);

byte[] RawVarint(ulong value)
{
    using var ms = new MemoryStream();
    WriteVarint(ms, value);
    return ms.ToArray();
}

void WriteVarint(Stream s, ulong value)
{
    while (value >= 0x80) { s.WriteByte((byte)(value | 0x80)); value >>= 7; }
    s.WriteByte((byte)value);
}

byte[] Concat(params byte[][] parts)
{
    using var ms = new MemoryStream();
    foreach (var p in parts) ms.Write(p, 0, p.Length);
    return ms.ToArray();
}
CSEOF

echo "Building fixture generator (BCL-only, no package downloads)..."
dotnet build "$GEN_DIR/GenFixture.csproj" -c Release -v quiet --nologo

echo ""
echo "Running fixture generator..."
dotnet "$GEN_DIR/bin/Release/net10.0/GenFixture.dll" "$FIXTURE_DIR"

# Update a manifest's checksum and size from the generated model.
update_manifest() {
    local model="$1" manifest="$2"
    local sha size
    sha=$(sha256sum "$model" | cut -d' ' -f1)
    size=$(stat -c%s "$model")

    if command -v python3 >/dev/null 2>&1; then
        SHA256="$sha" SIZE="$size" python3 - "$manifest" << 'PYEOF'
# Targeted in-place patch: preserves all other manifest formatting.
import os, re, sys
path = sys.argv[1]
with open(path) as f:
    text = f.read()
text = re.sub(r'"sha256": "[^"]*"', f'"sha256": "{os.environ["SHA256"]}"', text)
text = re.sub(r'"sizeBytes": \d+', f'"sizeBytes": {os.environ["SIZE"]}', text)
with open(path, "w") as f:
    f.write(text)
print(f"Updated {path}: sha256={os.environ['SHA256']} sizeBytes={os.environ['SIZE']}")
PYEOF
    else
        echo ""
        echo "python3 not found; update $manifest manually with:"
        echo "  sha256: $sha"
        echo "  sizeBytes: $size"
    fi
}

echo ""
echo "=== Fixtures generated ==="
update_manifest "$FIXTURE_DIR/model.onnx" "$MANIFEST"
update_manifest "$FIXTURE_DIR/typed-outputs.onnx" "$TYPED_MANIFEST"

echo ""
echo "Verify with:"
echo "  dotnet test LinML.slnx -c Release"
