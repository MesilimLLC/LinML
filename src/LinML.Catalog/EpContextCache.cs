using System.Security.Cryptography;
using System.Text;
using Microsoft.ML.OnnxRuntime;

namespace LinML.Catalog;

/// <summary>
/// Compiled-model (EP context) caching: deterministic cache paths keyed by
/// model digest, EP identity, and ORT version, plus the session-options wiring
/// that turns the mechanism on.
///
/// ORT's ep.context_enable/ep.context_file_path session config entries are the
/// production-proven compile cache path: when the file named by
/// ep.context_file_path does not exist, a compiling EP writes its compiled
/// model there at session creation; when it exists, the EP loads the
/// pre-compiled form and session creation skips the compile step. This is the
/// implicit-cache half of the WinML compile-cache pillar; the explicit
/// compile-for-EP API surface (EpContextConfig family) arrives with ORT 1.32
/// and is deliberately out of scope for this slice.
///
/// EP support varies: QNN and several plugin EPs honor ep.context; OpenVINO
/// uses its own cache_dir provider option instead; CPU trivially compiles.
/// Unknown config entries are ignored by EPs that do not implement the
/// mechanism, so enabling it is safe even where it is a no-op.
/// </summary>
public static class EpContextCache
{
    /// <summary>
    /// Derives the deterministic context-file path for a model. The key is
    /// (EP name, ORT version, SHA-256 of the model bytes), because a compiled
    /// blob is only meaningful to the EP build that produced it; keying by
    /// ORT version makes runtime upgrades invalidate naturally instead of
    /// loading stale blobs. Same-EP heterogeneous multi-device boxes can
    /// share a blob or not depending on the EP; callers needing per-device
    /// separation should pass a device-qualified <paramref name="epKey"/>.
    /// </summary>
    /// <param name="cacheRoot">Cache root directory (e.g. ~/.cache/linml).</param>
    /// <param name="epKey">EP identity, typically the provider id value.</param>
    /// <param name="ortVersion">ORT runtime version string.</param>
    /// <param name="modelBytes">The exact model bytes the session will load.</param>
    public static string ContextFilePath(string cacheRoot, string epKey, string ortVersion, ReadOnlySpan<byte> modelBytes)
    {
        ArgumentException.ThrowIfNullOrEmpty(cacheRoot);
        ArgumentException.ThrowIfNullOrEmpty(epKey);
        string digest = Convert.ToHexString(SHA256.HashData(modelBytes)).ToLowerInvariant();
        string safeEp = Sanitize(epKey);
        string safeOrt = Sanitize(ortVersion);
        return Path.Combine(cacheRoot, "ep-context", safeEp, safeOrt, digest + ".onnx.bin");
    }

    /// <summary>
    /// Derives the deterministic path for an explicitly AOT-compiled model artifact
    /// (embed-mode .onnx produced by the ORT compile API), keyed exactly like the
    /// implicit context cache so the two mechanisms share invalidation semantics.
    /// </summary>
    public static string CompiledModelPath(string cacheRoot, string epKey, string ortVersion, ReadOnlySpan<byte> modelBytes)
    {
        string contextPath = ContextFilePath(cacheRoot, epKey, ortVersion, modelBytes);
        return contextPath[..^".onnx.bin".Length] + ".compiled.onnx";
    }

    /// <summary>
    /// Enables the EP context compile cache on <paramref name="options"/> for
    /// a session that will load <paramref name="modelBytes"/>. Creates the
    /// cache directory so the EP can write the blob on first compile.
    /// Returns the context file path used.
    /// </summary>
    public static string Enable(
        SessionOptions options,
        string cacheRoot,
        string epKey,
        string ortVersion,
        ReadOnlySpan<byte> modelBytes)
    {
        ArgumentNullException.ThrowIfNull(options);
        string path = ContextFilePath(cacheRoot, epKey, ortVersion, modelBytes);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        options.AddSessionConfigEntry("ep.context_enable", "1");
        options.AddSessionConfigEntry("ep.context_file_path", path);
        return path;
    }

    private static string Sanitize(string value)
    {
        var sb = new StringBuilder(value.Length);
        foreach (char c in value)
        {
            sb.Append(char.IsLetterOrDigit(c) || c is '.' or '-' or '_' ? c : '_');
        }
        return sb.ToString();
    }
}
