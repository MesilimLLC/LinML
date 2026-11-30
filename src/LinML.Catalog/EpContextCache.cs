using System.Collections.Concurrent;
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
/// produced by `linml compile` are keyed by (EP, plugin build, ORT version,
/// model digest, and provider options) via CompiledModelPath and are preferred over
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
    /// Root of the cache: <c>$XDG_CACHE_HOME/linml</c> or <c>~/.cache/linml</c>.
    /// All cache layout knowledge in this class (and the compiled-artifact path in
    /// <see cref="CompiledModelPath(string, string, string, string, IReadOnlyDictionary{string, string})"/>)
    /// hangs off this root.
    /// </summary>
    public static string CacheRoot() =>
        Path.Combine(
            Environment.GetEnvironmentVariable("XDG_CACHE_HOME") is { Length: > 0 } xdg
                ? xdg
                : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache"),
            "linml");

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
    /// <param name="options">Provider options the blob will be compiled with; part of
    /// the key for the same reason as in <see cref="CompiledModelPath(string, string, string, string, IReadOnlyDictionary{string, string})"/>.</param>
    public static string ContextFilePath(
        string cacheRoot,
        string epKey,
        string ortVersion,
        ReadOnlySpan<byte> modelBytes,
        IReadOnlyDictionary<string, string>? options = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(cacheRoot);
        ArgumentException.ThrowIfNullOrEmpty(epKey);
        string digest = Convert.ToHexString(SHA256.HashData(modelBytes)).ToLowerInvariant();
        string safeOrt = Sanitize(ortVersion);
        return Path.Combine(cacheRoot, "ep-context", EpDirectoryName(epKey, options), safeOrt, digest + ".onnx.bin");
    }

    /// <summary>
    /// Derives the deterministic path for an explicitly AOT-compiled model artifact
    /// (embed-mode .onnx produced by the ORT compile API), keyed by the model, EP,
    /// ORT version, provider options, and registered plugin build when available.
    /// </summary>
    public static string CompiledModelPath(string cacheRoot, string epKey, string ortVersion, ReadOnlySpan<byte> modelBytes) =>
        CompiledModelPath(cacheRoot, epKey, ortVersion, Convert.ToHexString(SHA256.HashData(modelBytes)).ToLowerInvariant(), options: null);

    /// <summary>
    /// Compiled-artifact path keyed by a precomputed <see cref="ModelDigest"/> and the
    /// provider options the artifact was compiled with. Options are part of the key
    /// because settings baked into the compiled graph or EP context cannot be changed
    /// by re-applying options at session creation. A registered plugin library's
    /// digest is also included so a replacement build cannot select an old artifact.
    /// </summary>
    public static string CompiledModelPath(
        string cacheRoot,
        string epKey,
        string ortVersion,
        string modelDigest,
        IReadOnlyDictionary<string, string>? options) =>
        CompiledModelPath(cacheRoot, epKey, ortVersion, modelDigest, options, PluginBuildDigest(epKey));

    /// <summary>
    /// Compiled-artifact path including a digest of the registered plugin build so a
    /// library replaced at the same path cannot reuse an artifact from its old build.
    /// </summary>
    internal static string CompiledModelPath(
        string cacheRoot,
        string epKey,
        string ortVersion,
        string modelDigest,
        IReadOnlyDictionary<string, string>? options,
        string? pluginBuildDigest)
    {
        ArgumentException.ThrowIfNullOrEmpty(cacheRoot);
        ArgumentException.ThrowIfNullOrEmpty(epKey);
        ArgumentException.ThrowIfNullOrEmpty(modelDigest);
        return Path.Combine(
            cacheRoot,
            "ep-context",
            EpDirectoryName(epKey, options, pluginBuildDigest),
            Sanitize(ortVersion),
            modelDigest + ".compiled.onnx");
    }

    /// <summary>
    /// Computes a stable identity for the registered plugin library used by an EP.
    /// The supplied library map and paths already registered in this process are
    /// both checked, including callers that rely on catalog registration.
    /// Returns an empty string for providers without a registered plugin library.
    /// </summary>
    internal static string PluginBuildDigest(
        string epKey,
        IReadOnlyDictionary<string, string>? registeredLibraries = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(epKey);

        var aliases = PluginAliases(epKey);
        var pathComparer = OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;
        var paths = new SortedSet<string>(pathComparer);
        if (registeredLibraries is not null)
        {
            foreach (var (name, path) in registeredLibraries)
            {
                if (aliases.Contains(name) && !string.IsNullOrWhiteSpace(path))
                {
                    paths.Add(Path.GetFullPath(path));
                }
            }
        }

        foreach (string alias in aliases)
        {
            if (PluginLibraryRegistry.RegisteredPath(alias) is { Length: > 0 } path)
            {
                paths.Add(Path.GetFullPath(path));
            }
        }

        if (paths.Count == 0)
        {
            return string.Empty;
        }

        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (string path in paths)
        {
            hash.AppendData(Encoding.UTF8.GetBytes(Path.GetFileName(path)));
            hash.AppendData([0]);
            using var library = File.OpenRead(path);
            hash.AppendData(SHA256.HashData(library));
        }
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    /// <summary>
    /// Streaming SHA-256 identity of a model: the .onnx file plus external tensor
    /// data from its directory tree. A file is treated as referenced when its UTF-8
    /// relative path occurs in the model bytes (a superset only adds invalidation).
    /// Never buffers the whole model in memory.
    /// </summary>
    public static string ModelDigest(string modelPath)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        string fullPath = Path.GetFullPath(modelPath);
        string dir = Path.GetDirectoryName(fullPath)!;

        // Cheap metadata check first: the digest is a pure function of the model bytes
        // plus the contents of whichever sibling files it references, so identical
        // metadata means an identical digest and the expensive rehash can be skipped.
        var modelInfo = new FileInfo(fullPath);
        var siblingStamps = new List<(string Name, long Length, DateTime WriteUtc)>();
        foreach (string file in EnumerateSiblingFiles(dir))
        {
            if (string.Equals(file, fullPath, StringComparison.Ordinal))
            {
                continue;
            }
            var info = new FileInfo(file);
            siblingStamps.Add((Path.GetRelativePath(dir, file).Replace(Path.DirectorySeparatorChar, '/'), info.Length, info.LastWriteTimeUtc));
        }
        siblingStamps.Sort((a, b) => string.CompareOrdinal(a.Name, b.Name));
        if (DigestMemo.TryGetValue(fullPath, out var memo)
            && memo.ModelLength == modelInfo.Length
            && memo.ModelWriteUtc == modelInfo.LastWriteTimeUtc
            && memo.Siblings.SequenceEqual(siblingStamps))
        {
            return memo.Digest;
        }

        string digest = ComputeModelDigest(fullPath);
        DigestMemo[fullPath] = new DigestMemoEntry(modelInfo.Length, modelInfo.LastWriteTimeUtc, siblingStamps.ToArray(), digest);
        return digest;
    }

    private sealed record DigestMemoEntry(
        long ModelLength,
        DateTime ModelWriteUtc,
        (string Name, long Length, DateTime WriteUtc)[] Siblings,
        string Digest);

    private static readonly ConcurrentDictionary<string, DigestMemoEntry> DigestMemo = new(StringComparer.Ordinal);

    private static string ComputeModelDigest(string fullPath)
    {
        string dir = Path.GetDirectoryName(fullPath)!;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var referenced = ScanModel(fullPath, fullPath, hash);
        if (referenced.Count > 0)
        {
            byte[] scratch = new byte[ChunkSize];
            foreach (string path in referenced)
            {
                hash.AppendData(Encoding.UTF8.GetBytes("\n" + path + "\n"));
                using var external = File.OpenRead(Path.Combine(dir, path));
                int read;
                while ((read = external.Read(scratch)) > 0)
                {
                    hash.AppendData(scratch, 0, read);
                }
            }
        }
        return Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant();
    }

    /// <summary>
    /// Copies the model and its referenced external data into an empty private
    /// directory owned by the caller, preserving paths relative to the model.
    /// </summary>
    public static string CopyModelSnapshot(string modelPath, string snapshotDirectory)
    {
        string source = Path.GetFullPath(modelPath);
        string dir = Path.GetDirectoryName(source)!;
        string snapshot = Path.Combine(snapshotDirectory, Path.GetFileName(source));
        File.Copy(source, snapshot);
        // Discover weights from the copied graph, even if the source graph changes.
        foreach (string path in ScanModel(snapshot, source))
        {
            string destination = Path.Combine(snapshotDirectory, path);
            Directory.CreateDirectory(Path.GetDirectoryName(destination)!);
            File.Copy(Path.Combine(dir, path), destination);
        }
        return snapshot;
    }

    private const int ChunkSize = 1 << 20;

    // Follow file links as before, but do not recurse through linked directories.
    private static IEnumerable<string> EnumerateSiblingFiles(string dir)
        => new System.IO.Enumeration.FileSystemEnumerable<string>(
            dir, (ref System.IO.Enumeration.FileSystemEntry entry) => entry.ToFullPath(),
            new EnumerationOptions { RecurseSubdirectories = true, AttributesToSkip = 0, IgnoreInaccessible = true })
        {
            ShouldIncludePredicate = (ref System.IO.Enumeration.FileSystemEntry entry) => !entry.IsDirectory,
            ShouldRecursePredicate = (ref System.IO.Enumeration.FileSystemEntry entry) =>
                (entry.Attributes & FileAttributes.ReparsePoint) == 0,
        };

    private static SortedSet<string> ScanModel(string modelPath, string sourcePath, IncrementalHash? hash = null)
    {
        string dir = Path.GetDirectoryName(sourcePath)!;
        var candidates = new List<(string Path, byte[] Bytes)>();
        int maxPathLength = 0;
        foreach (string file in EnumerateSiblingFiles(dir))
        {
            if (string.Equals(file, sourcePath, StringComparison.Ordinal))
            {
                continue;
            }

            string relative = Path.GetRelativePath(dir, file);
            string normalized = relative.Replace(Path.DirectorySeparatorChar, '/');
            byte[] bytes = Encoding.UTF8.GetBytes(normalized);
            candidates.Add((normalized, bytes));
            if (normalized != relative)
            {
                candidates.Add((normalized, Encoding.UTF8.GetBytes(relative)));
            }
            maxPathLength = Math.Max(maxPathLength, bytes.Length);
        }

        var referenced = new SortedSet<string>(StringComparer.Ordinal);
        byte[] scratch = new byte[ChunkSize + maxPathLength];
        int carry = 0;
        using var model = File.OpenRead(modelPath);
        int read;
        while ((read = model.Read(scratch, carry, ChunkSize)) > 0)
        {
            hash?.AppendData(scratch, carry, read);
            ReadOnlySpan<byte> window = scratch.AsSpan(0, carry + read);
            foreach (var (path, bytes) in candidates)
            {
                if (!referenced.Contains(path) && window.IndexOf(bytes) >= 0)
                {
                    referenced.Add(path);
                }
            }
            // Keep enough tail to match a path that straddles the next chunk.
            int keep = Math.Min(Math.Max(maxPathLength - 1, 0), window.Length);
            Buffer.BlockCopy(scratch, window.Length - keep, scratch, 0, keep);
            carry = keep;
        }
        return referenced;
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
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(sb.ToString()))).ToLowerInvariant();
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
        ReadOnlySpan<byte> modelBytes,
        IReadOnlyDictionary<string, string>? providerOptions = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        string path = ContextFilePath(cacheRoot, epKey, ortVersion, modelBytes, providerOptions);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        options.AddSessionConfigEntry("ep.context_enable", "1");
        options.AddSessionConfigEntry("ep.context_file_path", path);
        return path;
    }

    private static HashSet<string> PluginAliases(string epKey)
    {
        var spec = KnownPlugins.All.FirstOrDefault(plugin =>
            string.Equals(plugin.Id.Value, epKey, StringComparison.OrdinalIgnoreCase)
            || string.Equals(plugin.RegistrationName, epKey, StringComparison.OrdinalIgnoreCase));
        if (spec is null)
        {
            return new HashSet<string>([epKey], StringComparer.OrdinalIgnoreCase);
        }

        string shortName = spec.Id.Value switch
        {
            "NvTensorRTRTXExecutionProvider" => "trt-rtx",
            "OpenVINOExecutionProvider" => "openvino",
            "MIGraphXExecutionProvider" => "migraphx",
            "QNNExecutionProvider" => "qnn",
            _ => spec.Id.Value
        };
        return new HashSet<string>([spec.Id.Value, spec.RegistrationName, shortName], StringComparer.OrdinalIgnoreCase);
    }

    private static string EpDirectoryName(
        string epKey,
        IReadOnlyDictionary<string, string>? options,
        string? pluginBuildDigest = null)
    {
        string ep = Sanitize(epKey);
        string optionsDigest = OptionsDigest(options);
        string pluginSuffix = string.IsNullOrEmpty(pluginBuildDigest) ? string.Empty : $"-build{Sanitize(pluginBuildDigest)}";
        return optionsDigest.Length > 0 ? $"{ep}-opt{optionsDigest}{pluginSuffix}" : $"{ep}{pluginSuffix}";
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
