using LinML.Contracts;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>
/// The message for a run where no provider could execute the model. Without
/// --require-provider the run's exception is caught and the provider's reason is kept in the
/// fallback chain, so the message must carry those reasons rather than only provider names.
/// </summary>
public class AllProvidersFailedTests
{
    [Fact]
    public void Message_names_each_provider_with_the_reason_it_failed()
    {
        var chain = new List<FallbackStep>
        {
            new() { Provider = ProviderId.Cuda, Reason = "CUDA provider failed readiness at phase Load" },
            new() { Provider = ProviderId.Cpu, Reason = "Object reference not set to an instance of an object." },
        };

        string message = InferencePipeline.AllProvidersFailedMessage(chain);

        Assert.Equal(
            "All providers failed at execution: CUDAExecutionProvider: CUDA provider failed readiness at phase Load; " +
            "CPUExecutionProvider: Object reference not set to an instance of an object.",
            message);
    }
}
