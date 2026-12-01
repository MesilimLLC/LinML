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

        // The same verdict as strict mode: nothing was compiled, so there is no artifact.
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
