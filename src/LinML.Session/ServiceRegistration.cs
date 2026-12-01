using LinML.Catalog;
using LinML.Contracts;
using LinML.Policy;
using LinML.Runtime.Onnx;
using LinML.Runtime.Onnx.Providers;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Logging;

namespace LinML.Cli;

/// <summary>
/// Composition root shared by the CLI and the native library: registers the
/// standard service graph (discovery, selector, fallback policy, session
/// factory, readiness probes). Kept separate from Program so NativeAOT
/// consumers do not pull in the command line surface.
/// </summary>
public static class ServiceRegistration
{
    public static ServiceProvider BuildServices()
    {
        var services = new ServiceCollection();
        ConfigureServices(services);
        return services.BuildServiceProvider();
    }

    public static void ConfigureServices(IServiceCollection services)
    {
        services.AddLogging(builder => builder
            .SetMinimumLevel(LogLevel.Warning)
            .AddConsole(console => console.LogToStandardErrorThreshold = LogLevel.Trace));

        // Contracts implementations
        services.AddSingleton<IProviderDiscovery, OnnxProviderDiscovery>();
        services.AddSingleton<OnnxProviderDiscovery>();

        // Policy
        services.AddSingleton<ProviderSelector>();
        services.AddSingleton<FallbackPolicy>();

        // Runtime
        services.AddSingleton<IInferenceSessionFactory, OnnxSessionFactory>();
        services.AddSingleton<OnnxSessionFactory>();
        services.AddSingleton<ModelSmokeRunner>();
        services.AddSingleton<IModelInspector, OnnxModelInspector>();
        services.AddSingleton<OnnxModelInspector>();

        // Providers
        services.AddSingleton<CudaReadinessProbe>();

        // Readiness probe adapter (wraps CudaReadinessProbe into IProviderReadinessProbe)
        services.AddSingleton<IProviderReadinessProbe, ReadinessProbeAdapter>();
    }
}

/// <summary>
/// Adapter that routes readiness probes to the appropriate provider-specific probe.
/// </summary>
internal sealed class ReadinessProbeAdapter : IProviderReadinessProbe
{
    private readonly CudaReadinessProbe _cudaProbe;
    private readonly ILogger<ReadinessProbeAdapter> _logger;

    public ReadinessProbeAdapter(CudaReadinessProbe cudaProbe, ILogger<ReadinessProbeAdapter> logger)
    {
        _cudaProbe = cudaProbe;
        _logger = logger;
    }

    public ProviderReadinessReport Probe(ProviderId provider, CancellationToken cancellationToken = default)
    {
        return provider.Value switch
        {
            "CPUExecutionProvider" => ProbeCpu(),
            "CUDAExecutionProvider" => _cudaProbe.Probe(cancellationToken),
            "OpenVINOExecutionProvider" => new LinML.Runtime.Onnx.Providers.GenericReadinessProbe(_logger).Probe(provider, cancellationToken: cancellationToken),
            // All other providers (TensorRT, TRT-RTX plugin, QNN,
            // MIGraphX, ...) get the generic Load+Append probe.
            _ => new LinML.Runtime.Onnx.Providers.GenericReadinessProbe(_logger).Probe(provider, cancellationToken: cancellationToken)
        };
    }

    private static ProviderReadinessReport ProbeCpu()
    {
        // CPU is always available in standard ORT builds. Load+Append only;
        // the Smoke phase (real inference) requires a model — see doctor --model.
        return new ProviderReadinessReport
        {
            Provider = ProviderId.Cpu,
            IsReady = true,
            PhaseResults =
            [
                new ReadinessPhaseResult { Phase = ReadinessPhase.Load, Success = true },
                new ReadinessPhaseResult { Phase = ReadinessPhase.Append, Success = true }
            ]
        };
    }
}
