using LinML.Contracts;
using LinML.Runtime.Onnx;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>
/// The exit-3 message for a required provider whose session could not be used. "Unavailable"
/// is reserved for a provider the host cannot run at all; a provider that loads but cannot
/// create a session for this model must not be described that way.
/// </summary>
public class RequiredProviderFailureTests
{
    [Fact]
    public void FailedSessionCreation_SaysTheProviderCouldNotCreateASession()
    {
        string message = InferencePipeline.RequiredProviderFailure(
            ProviderId.Tensorrt, new InvalidOperationException("TensorRT input has no shape specified"));

        Assert.Equal(
            "Required provider 'TensorrtExecutionProvider' could not create a session for this model: TensorRT input has no shape specified",
            message);
        Assert.DoesNotContain("unavailable", message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ClaimedNoNodes_SaysTheProviderCannotRunTheModel()
    {
        string message = InferencePipeline.RequiredProviderFailure(
            ProviderId.TensorrtRtx, new ProviderClaimedNoNodesException("NvTensorRTRTXExecutionProvider", 458));

        Assert.StartsWith("Required provider 'NvTensorRTRTXExecutionProvider' cannot run this model: ", message, StringComparison.Ordinal);
    }
}
