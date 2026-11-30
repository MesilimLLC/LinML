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
    }
}
