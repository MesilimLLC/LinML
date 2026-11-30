using LinML.Contracts;
using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;

namespace LinML.Runtime.Onnx;

/// <summary>
/// Creates ONNX Runtime inference sessions for specific providers.
/// </summary>
public sealed class OnnxSessionFactory : IInferenceSessionFactory
{
    private readonly ILogger<OnnxSessionFactory> _logger;

    public OnnxSessionFactory(ILogger<OnnxSessionFactory> logger)
    {
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public IInferenceSession CreateSession(
        ModelIdentity model,
        ProviderId provider,
        IReadOnlyDictionary<string, string>? options = null,
        bool enableProfiling = false,
        IReadOnlyDictionary<string, string>? epLibraries = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(provider);

        _logger.LogInformation("Creating session for model {Model} with provider {Provider}",
            model.Path, provider);

        using var sessionOptions = new SessionOptions();
        sessionOptions.EnableProfiling = enableProfiling;

        EpAppender.Append(sessionOptions, provider, options, epLibraries);

        // Prefer an explicitly AOT-compiled artifact when one exists for this exact
        // (provider, plugin build, ORT version, model digest, provider options) key:
        // session creation then skips the compile step entirely. A stale or
        // incompatible artifact falls back to the original model rather than failing.
        string? compiledArtifact = TryFindCompiledArtifact(model, provider, options, epLibraries);
        InferenceSession session;
        if (compiledArtifact is not null)
        {
            try
            {
                session = new InferenceSession(compiledArtifact, sessionOptions);
                _logger.LogInformation("Session created from AOT-compiled artifact {Artifact}", compiledArtifact);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                _logger.LogWarning("Compiled artifact {Artifact} rejected ({Error}); falling back to original model", compiledArtifact, ex.Message);
                session = new InferenceSession(model.Path, sessionOptions);
            }
        }
        else
        {
            session = new InferenceSession(model.Path, sessionOptions);
        }

        // Providers can leave a handled CUDA error latched on this thread; do not let
        // it fail the next provider's first kernel (see CudaStickyError).
        CudaStickyError.Clear();

        return new OnnxInferenceSession(session, model, provider, _logger, enableProfiling);
    }

    private static string? TryFindCompiledArtifact(
        ModelIdentity model,
        ProviderId provider,
        IReadOnlyDictionary<string, string>? options,
        IReadOnlyDictionary<string, string>? epLibraries)
    {
        try
        {
            string cacheRoot = Path.Combine(
                Environment.GetEnvironmentVariable("XDG_CACHE_HOME") is { Length: > 0 } xdg
                    ? xdg
                    : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache"),
                "linml");
            string path = LinML.Catalog.EpContextCache.CompiledModelPath(
                cacheRoot,
                provider.Value,
                OnnxRuntimeDiagnostics.GetRuntimeVersion(),
                LinML.Catalog.EpContextCache.ModelDigest(model.Path),
                options,
                LinML.Catalog.EpContextCache.PluginBuildDigest(provider.Value, epLibraries));
            return File.Exists(path) ? path : null;
        }
        catch (Exception)
        {
            return null;
        }
    }
}
