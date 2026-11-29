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
/// implicit-cache half of the compile-cache pillar. The explicit half is
/// ahead-of-time compilation through the ORT 1.32 compile API: artifacts
/// produced by `linml compile` are keyed by the same (EP, ORT version, model
/// digest, plus provider options) via CompiledModelPath and are preferred over
/// the original model at session creation when present.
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
    public static string CompiledModelPath(string cacheRoot, string epKey, string ortVersion, ReadOnlySpan<byte> modelBytes) =>
        CompiledModelPath(cacheRoot, epKey, ortVersion, Convert.ToHexString(SHA256.HashData(modelBytes)).ToLowerInvariant(), options: null);

    /// <summary>
    /// Compiled-artifact path keyed by a precomputed <see cref="ModelDigest"/> and the
    /// provider options the artifact was compiled with. Options are part of the key
    /// because settings baked into the compiled graph or EP context cannot be changed
    /// by re-applying options at session creation.
    /// </summary>
    public static string CompiledModelPath(
        string cacheRoot,
        string epKey,
        string ortVersion,
        string modelDigest,
        IReadOnlyDictionary<string, string>? options)
    {
        ArgumentException.ThrowIfNullOrEmpty(cacheRoot);
        ArgumentException.ThrowIfNullOrEmpty(epKey);
        ArgumentException.ThrowIfNullOrEmpty(modelDigest);
        string ep = Sanitize(epKey);
        string optionsDigest = OptionsDigest(options);
        if (optionsDigest.Length > 0)
        {
            ep = $"{ep}-opt{optionsDigest}";
        }
        return Path.Combine(cacheRoot, "ep-context", ep, Sanitize(ortVersion), modelDigest + ".compiled.onnx");
    }

    /// <summary>
    /// Streaming SHA-256 identity of a model: the .onnx file plus any sibling files it
    /// references as external tensor data. Those weights live outside the .onnx
    /// protobuf, so hashing only the .onnx would let a weight update reuse a stale
    /// compiled artifact. A sibling is treated as referenced when its file name occurs
    /// in the model bytes (a superset is safe: it only adds invalidation). Only
    /// non-recursive siblings are considered. Never buffers the whole model in memory.
    /// </summary>
    public static string ModelDigest(string modelPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        string fullPath = Path.GetFullPath(modelPath);
        string dir = Path.GetDirectoryName(fullPath)!;
        string self = Path.GetFileName(fullPath);

        var siblings = new List<(string Name, byte[] Bytes)>();
        foreach (string file in Directory.EnumerateFiles(dir))
        {
            string name = Path.GetFileName(file);
            if (!string.Equals(name, self, StringComparison.Ordinal))
            {
                siblings.Add((name, Encoding.UTF8.GetBytes(name)));
            }
        }
        int maxNameLength = 0;
        foreach (var s in siblings)
        {
            maxNameLength = Math.Max(maxNameLength, s.Bytes.Length);
        }

        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var referenced = new SortedSet<string>(StringComparer.Ordinal);

        const int ChunkSize = 1 << 20;
        byte[] scratch = new byte[ChunkSize + maxNameLength];
        int carry = 0;
        using (var model = File.OpenRead(fullPath))
        {
            int read;
            while ((read = model.Read(scratch, carry, ChunkSize)) > 0)
            {
                hash.AppendData(scratch, carry, read);
                ReadOnlySpan<byte> window = scratch.AsSpan(0, carry + read);
                foreach (var s in siblings)
                {
                    if (!referenced.Contains(s.Name) && window.IndexOf(new ReadOnlySpan<byte>(s.Bytes)) >= 0)
                    {
                        referenced.Add(s.Name);
                    }
                }
                // Keep just enough tail to match a name that straddles the next chunk.
                int keep = Math.Min(Math.Max(maxNameLength - 1, 0), window.Length);
                Buffer.BlockCopy(scratch, window.Length - keep, scratch, 0, keep);
                carry = keep;
            }
        }

        foreach (string name in referenced)
        {
            hash.AppendData(Encoding.UTF8.GetBytes("\n" + name + "\n"));
            using var external = File.OpenRead(Path.Combine(dir, name));
            while ((carry = external.Read(scratch, 0, scratch.Length)) > 0)
            {
                hash.AppendData(scratch, 0, carry);
            }
        }

        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    /// <summary>
    /// Short, stable digest of provider options (sorted key=value pairs), or empty
    /// when there are none.
    /// </summary>
    public static string OptionsDigest(IReadOnlyDictionary<string, string>? options)
    {
        if (options is null || options.Count == 0)
        {
            return string.Empty;
        }
        var keys = new List<string>(options.Keys);
        keys.Sort(StringComparer.Ordinal);
        var sb = new StringBuilder();
        foreach (string key in keys)
        {
            sb.Append(key).Append('=').Append(options[key]).Append('\n');
        }
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(sb.ToString())))[..16].ToLowerInvariant();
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
