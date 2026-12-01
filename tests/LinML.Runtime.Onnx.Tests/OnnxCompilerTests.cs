using LinML.Contracts;
using LinML.Runtime.Onnx;
using System.Text;
using Xunit;

namespace LinML.Runtime.Onnx.Tests;

public sealed class OnnxCompilerTests
{
    [Theory]
    [InlineData("CPUExecutionProvider", true)]
    [InlineData("CUDAExecutionProvider", true)]
    [InlineData("TensorrtExecutionProvider", true)]
    [InlineData("NvTensorRTRTXExecutionProvider", false)]
    [InlineData("OpenVINOExecutionProvider", false)]
    [InlineData("QNNExecutionProvider", false)]
    public void Only_known_non_compiling_providers_are_classified_as_unsupported(
        string provider,
        bool expected)
    {
        Assert.Equal(expected, OnnxCompiler.IsKnownNonCompilingProvider(new ProviderId(provider)));
    }

    // Pins the zero-node compile contract against the CPU EP, which has no compile API:
    // strict and partial mode must both fail with the unsupported verdict and leave no
    // artifact. A partial compile that produced no EPContext node is not an artifact
    // worth keeping: ORT writes it anyway, and for TensorRT it is not even loadable
    // (it holds fused TRTKernel nodes that no runtime can resolve), so publishing it
    // would make every later session creation reject it and silently fall back.
    private static string FixtureModel()
    {
        string model = Path.Combine(AppContext.BaseDirectory, "fixtures", "model.onnx");
        Assert.True(File.Exists(model), $"Fixture not copied to the test output: {model}");
        return model;
    }

    [Fact]
    public void Compile_Cpu_StrictMode_FailsUnsupportedWithoutArtifact()
    {
        string output = Path.Combine(Path.GetTempPath(), $"linml-strict-{Guid.NewGuid():N}.onnx");
        try
        {
            var outcome = OnnxCompiler.CompileForProvider(
                FixtureModel(), ProviderId.Cpu, output, errorIfNoNodesCompiled: true);

            Assert.False(outcome.Success);
            Assert.True(outcome.Unsupported);
            Assert.False(File.Exists(output), "a failed strict compile must not leave an artifact");
        }
        finally
        {
            if (File.Exists(output)) File.Delete(output);
        }
    }

    [Fact]
    public void Compile_Cpu_PartialMode_NothingCompiled_PublishesNoArtifact()
    {
        using var dir = new TempDirectory();
        string output = Path.Combine(dir.Path, "partial.onnx");

        var outcome = OnnxCompiler.CompileForProvider(
            FixtureModel(), ProviderId.Cpu, output, errorIfNoNodesCompiled: false);

        // The verdict strict mode gives for the CPU EP: nothing was compiled, so no artifact.
        Assert.False(outcome.Success);
        Assert.True(outcome.Unsupported);
        Assert.Equal(0, outcome.ArtifactBytes);
        Assert.False(string.IsNullOrWhiteSpace(outcome.ErrorMessage));
        Assert.False(File.Exists(output), "a compile that produced no EPContext node must not publish an artifact");
        Assert.Empty(Directory.GetFileSystemEntries(dir.Path));
    }

    [Fact]
    public void Compile_Cpu_PartialMode_NothingCompiled_LeavesExistingOutputFileUntouched()
    {
        using var dir = new TempDirectory();
        string output = Path.Combine(dir.Path, "existing.onnx");
        byte[] existing = [1, 2, 3, 4, 5];
        File.WriteAllBytes(output, existing);

        var outcome = OnnxCompiler.CompileForProvider(
            FixtureModel(), ProviderId.Cpu, output, errorIfNoNodesCompiled: false);

        Assert.False(outcome.Success);
        Assert.Equal(existing, File.ReadAllBytes(output));
        Assert.Single(Directory.GetFileSystemEntries(dir.Path));
    }

    // compile --verify: an artifact that ORT cannot load is not published. The load check
    // runs on the freshly compiled temp file, before it replaces anything at outputPath.

    private static string WriteFile(TempDirectory dir, string name, byte[] bytes)
    {
        string path = Path.Combine(dir.Path, name);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    private static OnnxCompiler.CompileOutcome Finish(
        string temp, string output, Action<string>? verifyLoad, bool partialAllowed = true) =>
        OnnxCompiler.FinishCompile(
            temp, output, partialAllowed, verifyLoad, System.Diagnostics.Stopwatch.GetTimestamp());

    [Fact]
    public void FinishCompile_VerifyFails_PublishesNothingAndReportsTheLoadError()
    {
        using var dir = new TempDirectory();
        string temp = WriteFile(dir, "out.tmp-1.onnx", CreateModel("EPContext"));
        string output = Path.Combine(dir.Path, "out.onnx");

        var outcome = Finish(temp, output,
            _ => throw new InvalidOperationException("Fatal error: com.microsoft:Fused_0 is not a registered function/op"));

        Assert.False(outcome.Success);
        Assert.False(outcome.Unsupported);
        Assert.False(outcome.Verified);
        Assert.Equal(0, outcome.ArtifactBytes);
        Assert.Contains("failed to load", outcome.ErrorMessage);
        Assert.Contains("is not a registered function/op", outcome.ErrorMessage);
        Assert.False(File.Exists(output), "an artifact that does not load must not be published");
        Assert.Empty(Directory.GetFileSystemEntries(dir.Path));
    }

    [Fact]
    public void FinishCompile_VerifyFails_LeavesExistingOutputFileUntouched()
    {
        using var dir = new TempDirectory();
        string temp = WriteFile(dir, "out.tmp-1.onnx", CreateModel("EPContext"));
        string output = WriteFile(dir, "out.onnx", [9, 8, 7]);

        var outcome = Finish(temp, output, _ => throw new InvalidOperationException("no"));

        Assert.False(outcome.Success);
        Assert.Equal(new byte[] { 9, 8, 7 }, File.ReadAllBytes(output));
        Assert.Single(Directory.GetFileSystemEntries(dir.Path));
    }

    [Fact]
    public void FinishCompile_VerifyPasses_PublishesAndReportsVerified()
    {
        using var dir = new TempDirectory();
        byte[] artifact = CreateModel("EPContext");
        string temp = WriteFile(dir, "out.tmp-1.onnx", artifact);
        string output = Path.Combine(dir.Path, "out.onnx");
        string? loaded = null;
        bool existedWhenLoaded = false;

        var outcome = Finish(temp, output, path =>
        {
            loaded = path;
            existedWhenLoaded = File.Exists(path);
        });

        Assert.True(outcome.Success);
        Assert.True(outcome.Verified);
        Assert.Equal(artifact.Length, outcome.ArtifactBytes);
        Assert.Equal(artifact, File.ReadAllBytes(output));
        Assert.False(File.Exists(temp));
        // The check ran on the temp file, before it was moved into place.
        Assert.Equal(temp, loaded);
        Assert.True(existedWhenLoaded);
    }

    [Fact]
    public void FinishCompile_WithoutVerify_PublishesWithoutClaimingItWasVerified()
    {
        using var dir = new TempDirectory();
        string temp = WriteFile(dir, "out.tmp-1.onnx", CreateModel("EPContext"));
        string output = Path.Combine(dir.Path, "out.onnx");

        var outcome = Finish(temp, output, verifyLoad: null);

        Assert.True(outcome.Success);
        Assert.False(outcome.Verified);
        Assert.True(File.Exists(output));
    }

    [Fact]
    public void FinishCompile_NothingCompiled_DoesNotRunTheLoadCheck()
    {
        using var dir = new TempDirectory();
        string temp = WriteFile(dir, "out.tmp-1.onnx", CreateModel("Identity"));
        string output = Path.Combine(dir.Path, "out.onnx");
        bool ran = false;

        var outcome = Finish(temp, output, _ => ran = true);

        Assert.True(outcome.NothingCompiled);
        Assert.False(outcome.Verified);
        Assert.False(ran, "there is no artifact to load when nothing was compiled");
    }

    [Fact]
    public void VerifyLoads_RejectsAnArtifactOrtCannotLoad()
    {
        using var dir = new TempDirectory();
        // An EPContext node and no execution provider that can run it.
        string unloadable = WriteFile(dir, "unloadable.onnx", CreateModel("EPContext"));

        Assert.ThrowsAny<Exception>(() =>
            OnnxCompiler.VerifyLoads(unloadable, ProviderId.Cpu, options: null, epLibraries: null));
    }

    [Fact]
    public void VerifyLoads_AcceptsAnArtifactOrtCanLoad()
    {
        OnnxCompiler.VerifyLoads(FixtureModel(), ProviderId.Cpu, options: null, epLibraries: null);
    }

    private sealed class TempDirectory : IDisposable
    {
        public string Path { get; } = Directory.CreateTempSubdirectory("linml-compiler-test-").FullName;

        public void Dispose()
        {
            try { Directory.Delete(Path, recursive: true); } catch (IOException) { }
        }
    }

    [Fact]
    public void ContainsEpContextOperator_IgnoresUnrelatedModelText()
    {
        using var model = new MemoryStream(CreateModel("Identity"));

        Assert.False(OnnxCompiler.ContainsEpContextOperator(model));
    }

    [Fact]
    public void ContainsEpContextOperator_RecognizesNodeOperatorType()
    {
        using var model = new MemoryStream(CreateModel("EPContext"));

        Assert.True(OnnxCompiler.ContainsEpContextOperator(model));
    }

    // ORT partitions control-flow subgraphs too, so a compiled partition can sit in an
    // If/Loop branch instead of the main graph. The artifact check must see those nodes,
    // or a real artifact would be classified as a passthrough and discarded.
    [Fact]
    public void ContainsEpContextOperator_FindsEpContextNodeInsideSubgraph()
    {
        using var model = new MemoryStream(CreateModelWithSubgraphNode("EPContext"));

        Assert.True(OnnxCompiler.ContainsEpContextOperator(model));
    }

    [Fact]
    public void ContainsEpContextOperator_IgnoresOtherSubgraphNodes()
    {
        using var model = new MemoryStream(CreateModelWithSubgraphNode("Identity"));

        Assert.False(OnnxCompiler.ContainsEpContextOperator(model));
    }

    [Fact]
    public void ContainsEpContextOperator_StopsDescendingAtAPathologicalNestingDepth()
    {
        using var model = new MemoryStream(CreateModelWithNestedSubgraphs("EPContext", depth: 5000));

        // No stack overflow and no exception; a node that deep is simply not looked for.
        Assert.False(OnnxCompiler.ContainsEpContextOperator(model));
    }

    // The model inspector and the TensorRT compatibility analyzer read Parse() output;
    // looking inside subgraphs is opt-in for the artifact check, not a change to them.
    [Fact]
    public void Parse_ReportsOnlyMainGraphNodesByDefault()
    {
        using var model = new MemoryStream(CreateModelWithSubgraphNode("EPContext"));

        var parsed = OnnxProtobufReader.Parse(model);

        Assert.Equal(1, parsed.NodeCount);
        Assert.Equal(["If"], parsed.Operators);
    }

    /// <summary>A main-graph <c>If</c> node whose <c>then_branch</c> subgraph holds one node of <paramref name="operatorType"/>.</summary>
    private static byte[] CreateModelWithSubgraphNode(string operatorType) =>
        CreateModelWithNestedSubgraphs(operatorType, depth: 1);

    /// <summary><paramref name="depth"/> nested <c>If</c> subgraphs, the innermost holding one <paramref name="operatorType"/> node.</summary>
    private static byte[] CreateModelWithNestedSubgraphs(string operatorType, int depth)
    {
        byte[] graph = Concat(LengthDelimitedField(1, StringField(4, operatorType)));
        for (int level = 0; level < depth; level++)
        {
            byte[] attribute = Concat(
                StringField(1, "then_branch"),      // AttributeProto.name
                LengthDelimitedField(6, graph));    // AttributeProto.g
            byte[] ifNode = Concat(
                StringField(4, "If"),
                LengthDelimitedField(5, attribute)); // NodeProto.attribute
            graph = Concat(LengthDelimitedField(1, ifNode));
        }

        return Concat(LengthDelimitedField(7, graph));
    }

    /// <summary>A minimal ModelProto whose single node has <paramref name="operatorType"/> as its op_type.</summary>
    internal static byte[] CreateModel(string operatorType)
    {
        byte[] node = Concat(
            StringField(1, "EPContext"), // tensor input name
            StringField(3, "EPContext"), // node name
            StringField(4, operatorType),
            StringField(6, "EPContext")); // node doc string
        byte[] graph = Concat(LengthDelimitedField(1, node));
        byte[] metadataEntry = Concat(
            StringField(1, "EPContext"),
            StringField(2, "EPContext"));

        return Concat(
            StringField(6, "EPContext"), // model doc string
            LengthDelimitedField(7, graph),
            LengthDelimitedField(14, metadataEntry));
    }

    private static byte[] StringField(int fieldNumber, string value) =>
        LengthDelimitedField(fieldNumber, Encoding.UTF8.GetBytes(value));

    private static byte[] LengthDelimitedField(int fieldNumber, byte[] value)
    {
        using var stream = new MemoryStream();
        WriteVarint(stream, ((ulong)fieldNumber << 3) | 2);
        WriteVarint(stream, (ulong)value.Length);
        stream.Write(value);
        return stream.ToArray();
    }

    private static byte[] Concat(params byte[][] fields)
    {
        using var stream = new MemoryStream();
        foreach (byte[] field in fields)
        {
            stream.Write(field);
        }
        return stream.ToArray();
    }

    private static void WriteVarint(Stream stream, ulong value)
    {
        while (value >= 0x80)
        {
            stream.WriteByte((byte)((value & 0x7F) | 0x80));
            value >>= 7;
        }
        stream.WriteByte((byte)value);
    }
}
