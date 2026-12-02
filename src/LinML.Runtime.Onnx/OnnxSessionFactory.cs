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
        // Cheap bookkeeping during partitioning; lets VerifyProviderClaimedNodes read where nodes landed.
        sessionOptions.AddSessionConfigEntry(EpGraphAssignment.RecordConfigKey, "1");

        EpAppender.Append(sessionOptions, provider, options, epLibraries);

        // Prefer an explicitly AOT-compiled artifact when one exists for this exact
        // (provider, plugin build, ORT version, model digest, provider options) key:
        // session creation then skips the compile step entirely. A stale or
        // incompatible artifact falls back to the original model rather than failing.
        string? compiledArtifact = TryFindCompiledArtifact(model, provider, options, epLibraries);
        InferenceSession session;
        string artifactUse = ArtifactUseStates.None;
        if (compiledArtifact is not null)
        {
            try
            {
                session = new InferenceSession(compiledArtifact, sessionOptions);
                artifactUse = ArtifactUseStates.Used;
                _logger.LogInformation("Session created from AOT-compiled artifact {Artifact}", compiledArtifact);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                artifactUse = ArtifactUseStates.Rejected;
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

        try
        {
            VerifyProviderClaimedNodes(session, provider);
        }
        catch
        {
            // The check disposes the session only for its own rejection. Any other failure
            // would otherwise leave the native session handle with no owner.
            session.Dispose();
            throw;
        }

        return new OnnxInferenceSession(session, model, provider, _logger, enableProfiling, artifactUse);
    }

    /// <summary>
    /// Rejects a session whose provider claimed no nodes, so callers fall back (or fail under
    /// --require-provider) instead of reporting that provider while CPU runs everything.
    /// When the assignment cannot be read, the session is kept and the gap is logged.
    /// </summary>
    private void VerifyProviderClaimedNodes(InferenceSession session, ProviderId provider)
    {
        if (provider == ProviderId.Cpu)
        {
            return;
        }

        var counts = EpGraphAssignment.TryGetAssignedNodeCounts(session, out string? unavailable);
        if (counts is null)
        {
            _logger.LogDebug("EP graph assignment unavailable for {Provider}: {Reason}", provider, unavailable);
            return;
        }

        if (EpGraphAssignment.ClaimedNoNodes(counts, provider.Value, out int cpuNodes))
        {
            session.Dispose();
            throw new ProviderClaimedNoNodesException(provider.Value, cpuNodes);
        }
    }

    /// <summary>
    /// The cached artifact at <paramref name="path"/> when it is worth loading, otherwise null.
    /// An artifact with no EPContext node compiled nothing: earlier versions cached one for
    /// <c>compile --allow-partial</c>, and the built-in TensorRT EP's cannot be loaded at all,
    /// so every session would reject it and fall back. It is ignored, not deleted; deleting
    /// is for <c>linml compile</c> (which owns the key) and <c>linml cache</c>.
    /// </summary>
    internal string? UsableArtifact(string path)
    {
        if (!OnnxCompiler.IsPassthroughArtifact(path))
        {
            return path;
        }

        _logger.LogInformation(
            "Ignoring cached artifact {Artifact}: it contains no EPContext node, so nothing was compiled into it; loading the original model",
            path);
        return null;
    }

    private string? TryFindCompiledArtifact(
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
            return File.Exists(path) ? UsableArtifact(path) : null;
        }
        catch (Exception)
        {
            return null;
        }
    }
}
