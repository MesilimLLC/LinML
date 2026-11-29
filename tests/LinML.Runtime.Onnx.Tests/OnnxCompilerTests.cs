using LinML.Contracts;
using LinML.Runtime.Onnx;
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
/// <summary>
/// Pins the <see cref="OnnxCompiler"/> zero-node compile contract against the CPU EP,
/// which has no compile API: strict mode must fail with the unsupported verdict and
/// leave no artifact; partial mode must produce a passthrough artifact that still
/// reports unsupported (no EPContext nodes), never a false compile success.
/// </summary>
public class OnnxCompilerTests
{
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
    public void Compile_Cpu_PartialMode_ProducesPassthroughArtifactStillUnsupported()
    {
        string output = Path.Combine(Path.GetTempPath(), $"linml-partial-{Guid.NewGuid():N}.onnx");
        try
        {
            var outcome = OnnxCompiler.CompileForProvider(
                FixtureModel(), ProviderId.Cpu, output, errorIfNoNodesCompiled: false);

            Assert.True(outcome.Success);
            Assert.True(File.Exists(output));
            Assert.True(outcome.ArtifactBytes > 0);
            // Zero compiled nodes: the artifact is a passthrough copy, so the verdict
            // stays unsupported rather than misreporting a compile success.
            Assert.True(outcome.Unsupported);
        }
        finally
        {
            if (File.Exists(output)) File.Delete(output);
        }
    }
}
