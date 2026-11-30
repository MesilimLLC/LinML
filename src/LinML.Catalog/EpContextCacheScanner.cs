using System.Text;
using System.Text.Json;

namespace LinML.Catalog;

/// <summary>
/// Which cache artifact a file represents. CompiledArtifact entries are produced
/// by `linml compile`; EpContextBlob entries are the <c>ep.context</c> blobs that
/// ORT may write at session time when <see cref="EpContextCache.Enable"/> is used.
/// </summary>
public enum CacheArtifactKind
{
    /// <summary>A self-contained AOT-compiled model written by `linml compile` (*.compiled.onnx).</summary>
    CompiledArtifact,

    /// <summary>An ORT ep.context blob written during session creation (*.onnx.bin).</summary>
    EpContextBlob,
}

/// <summary>One artifact found under the ep-context cache root.</summary>
public sealed record CacheArtifact
{
    /// <summary>Absolute path of the artifact file.</summary>
    public required string Path { get; init; }

    /// <summary>Sanitized provider id from the cache directory (the part before any "-opt{hash}" suffix), e.g. "NvTensorRTRTXExecutionProvider".</summary>
    public required string Provider { get; init; }

    /// <summary>Options digest hex from the directory name (the "-opt{hash}" suffix), or null when compiled with no options.</summary>
    public string? OptionsDigest { get; init; }

    /// <summary>Plugin build digest hex from the directory name (the "-build{hash}" suffix), or null when compiled without a registered plugin build.</summary>
    public string? PluginBuildDigest { get; init; }

    /// <summary>ORT version directory the artifact lives under.</summary>
    public required string OrtVersion { get; init; }

    /// <summary>Model digest hex (the file name without extension).</summary>
    public required string Digest { get; init; }

    /// <summary>Whether this is an AOT-compiled model or an ORT ep.context blob.</summary>
    public required CacheArtifactKind Kind { get; init; }

    /// <summary>File size in bytes.</summary>
    public required long Bytes { get; init; }

    /// <summary>Last-write time (UTC) of the artifact file.</summary>
    public required DateTime LastWriteUtc { get; init; }

    /// <summary>Parsed sidecar for compiled artifacts, when present and valid; null otherwise.</summary>
    public CacheSidecar? Sidecar { get; init; }

    /// <summary>True when a sidecar file exists but could not be parsed (e.g. partial write from an older crash).</summary>
    public bool SidecarUnreadable { get; init; }
}

/// <summary>
/// Sidecar written next to a cache-keyed compiled artifact at compile time.
/// Records which model, provider and options produced it — information the
/// content-addressed file name deliberately does not carry.
/// </summary>
public sealed class CacheSidecar
{
    public int SchemaVersion { get; set; } = 1;
    public string? ModelPath { get; set; }
    public string? ModelDigest { get; set; }
    public string? Provider { get; set; }
    public string? OrtVersion { get; set; }
    public Dictionary<string, string>? Options { get; set; }
    public long ArtifactBytes { get; set; }
    public DateTimeOffset? CreatedUtc { get; set; }
    public string? LinmlVersion { get; set; }
}

/// <summary>
/// Scans, reads and deletes artifacts under the ep-context cache root.
/// Layout produced by <see cref="EpContextCache"/>:
/// <code>{root}/ep-context/{ep}[-opt{optionsDigestHex}][-build{pluginBuildDigestHex}]/{ortVersion}/{modelDigest}.compiled.onnx[.json]</code>
/// <code>{root}/ep-context/{ep}[-opt{optionsDigestHex}][-build{pluginBuildDigestHex}]/{ortVersion}/{modelDigest}.onnx.bin</code>
/// </summary>
public static class EpContextCacheScanner
{
    /// <summary>Sidecar suffix appended to the artifact file name.</summary>
    public const string SidecarSuffix = ".json";

    private static readonly System.Text.RegularExpressions.Regex EpDirPattern =
        new(@"^(?<ep>.+?)(?:-opt(?<opt>[0-9a-f]{64}))?(?:-build(?<build>[0-9a-f]{64}))?$", System.Text.RegularExpressions.RegexOptions.Compiled | System.Text.RegularExpressions.RegexOptions.CultureInvariant);

    private static readonly System.Text.RegularExpressions.Regex ArtifactFilePattern =
        new(@"^(?<digest>[0-9a-fA-F]{64})\.(?<kind>compiled\.onnx|onnx\.bin)$", System.Text.RegularExpressions.RegexOptions.Compiled | System.Text.RegularExpressions.RegexOptions.CultureInvariant);

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        WriteIndented = false,
    };

    /// <summary>Sidecar path for an artifact.</summary>
    public static string SidecarPathFor(string artifactPath) => artifactPath + SidecarSuffix;

    /// <summary>Writes the sidecar atomically (temp file + move).</summary>
    public static void WriteSidecar(string artifactPath, CacheSidecar sidecar)
    {
        string path = SidecarPathFor(artifactPath);
        string? dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
        {
            Directory.CreateDirectory(dir);
        }
        string temp = path + $".tmp-{Guid.NewGuid():N}";
        try
        {
            File.WriteAllText(temp, JsonSerializer.Serialize(sidecar, JsonOptions));
            File.Move(temp, path, overwrite: true);
        }
        finally
        {
            try { if (File.Exists(temp)) File.Delete(temp); } catch { /* best effort */ }
        }
    }

    /// <summary>Parses the sidecar for <paramref name="artifactPath"/>; returns null when missing or unreadable.</summary>
    public static CacheSidecar? ReadSidecar(string artifactPath)
    {
        string path = SidecarPathFor(artifactPath);
        if (!File.Exists(path))
        {
            return null;
        }
        try
        {
            return JsonSerializer.Deserialize<CacheSidecar>(File.ReadAllText(path), JsonOptions);
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>
    /// Lists every cache artifact under <paramref name="cacheRoot"/>. Never throws for a
    /// missing cache directory (empty list) or unreadable files; unreadable sidecars are
    /// surfaced via <see cref="CacheArtifact.SidecarUnreadable"/>.
    /// </summary>
    public static IReadOnlyList<CacheArtifact> ScanCache(string cacheRoot)
    {
        var results = new List<CacheArtifact>();
        string epRoot = Path.Combine(cacheRoot, "ep-context");
        if (!Directory.Exists(epRoot))
        {
            return results;
        }

        foreach (string epDir in SafeDirectories(epRoot))
        {
            string epName = Path.GetFileName(epDir);
            var (provider, optionsDigest, pluginBuildDigest) = ParseEpDirectory(epName);
            foreach (string ortDir in SafeDirectories(epDir))
            {
                string ort = Path.GetFileName(ortDir);
                foreach (string file in SafeFiles(ortDir))
                {
                    var match = ArtifactFilePattern.Match(Path.GetFileName(file));
                    if (!match.Success)
                    {
                        continue;
                    }
                    FileInfo info;
                    try
                    {
                        info = new FileInfo(file);
                        if (!info.Exists)
                        {
                            continue;
                        }
                    }
                    catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                    {
                        continue;
                    }

                    var kind = match.Groups["kind"].Value == "compiled.onnx"
                        ? CacheArtifactKind.CompiledArtifact
                        : CacheArtifactKind.EpContextBlob;
                    bool sidecarExists = kind == CacheArtifactKind.CompiledArtifact && File.Exists(SidecarPathFor(file));
                    CacheSidecar? sidecar = sidecarExists ? ReadSidecar(file) : null;
                    results.Add(new CacheArtifact
                    {
                        Path = file,
                        Provider = provider,
                        OptionsDigest = optionsDigest,
                        PluginBuildDigest = pluginBuildDigest,
                        OrtVersion = ort,
                        Digest = match.Groups["digest"].Value.ToLowerInvariant(),
                        Kind = kind,
                        Bytes = info.Length,
                        LastWriteUtc = info.LastWriteTimeUtc,
                        Sidecar = sidecar,
                        SidecarUnreadable = sidecarExists && sidecar is null,
                    });
                }
            }
        }

        results.Sort(static (a, b) =>
        {
            int c = string.CompareOrdinal(a.Provider, b.Provider);
            if (c != 0) return c;
            c = string.CompareOrdinal(a.OptionsDigest, b.OptionsDigest);
            if (c != 0) return c;
            c = string.CompareOrdinal(a.PluginBuildDigest, b.PluginBuildDigest);
            if (c != 0) return c;
            c = string.CompareOrdinal(a.OrtVersion, b.OrtVersion);
            if (c != 0) return c;
            return string.CompareOrdinal(a.Digest, b.Digest);
        });
        return results;
    }

    /// <summary>
    /// Deletes the given artifacts (and their sidecars), pruning cache directories left
    /// empty. Paths outside the ep-context root under <paramref name="cacheRoot"/> are
    /// refused. Returns the number of files deleted, bytes freed, and per-path errors.
    /// </summary>
    public static (int Deleted, long BytesFreed, IReadOnlyList<string> Errors) DeleteArtifacts(
        string cacheRoot, IEnumerable<CacheArtifact> artifacts)
    {
        string root = Path.GetFullPath(Path.Combine(cacheRoot, "ep-context"));
        string rootWithSep = root.EndsWith(Path.DirectorySeparatorChar) ? root : root + Path.DirectorySeparatorChar;
        int deleted = 0;
        long freed = 0;
        var errors = new List<string>();
        var touchedDirs = new HashSet<string>(StringComparer.Ordinal);

        foreach (var artifact in artifacts)
        {
            string full = Path.GetFullPath(artifact.Path);
            if (!full.StartsWith(rootWithSep, StringComparison.Ordinal))
            {
                errors.Add($"refusing to delete path outside {root}: {full}");
                continue;
            }
            if (HasReparsePointBetween(root, full))
            {
                errors.Add($"refusing to delete through a symlinked directory: {full}");
                continue;
            }
            foreach (string path in new[] { full, SidecarPathFor(full) })
            {
                try
                {
                    if (File.Exists(path))
                    {
                        long fileSize = path == full ? new FileInfo(path).Length : 0;
                        File.Delete(path);
                        if (path == full)
                        {
                            freed += fileSize;
                        }
                        deleted++;
                        var dir = Path.GetDirectoryName(path);
                        if (dir is not null) touchedDirs.Add(dir);
                    }
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
                {
                    errors.Add($"{path}: {ex.Message}");
                }
            }
        }

        // Prune directories left empty, deepest first, but never the root itself.
        foreach (string dir in touchedDirs.OrderByDescending(d => d.Length))
        {
            PruneEmptyDirectory(dir, root);
        }
        return (deleted, freed, errors);
    }

    private static void PruneEmptyDirectory(string dir, string root)
    {
        string current = Path.GetFullPath(dir);
        string rootFull = Path.GetFullPath(root);
        while (current.Length > rootFull.Length && current.StartsWith(rootFull, StringComparison.Ordinal))
        {
            try
            {
                var attributes = File.GetAttributes(current);
                if (!attributes.HasFlag(FileAttributes.ReparsePoint)
                    && !Directory.EnumerateFileSystemEntries(current).Any())
                {
                    Directory.Delete(current, recursive: false);
                    current = Path.GetDirectoryName(current)!;
                    continue;
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or DirectoryNotFoundException)
            {
                // Non-empty or raced; stop pruning this branch.
            }
            break;
        }
    }

    private static (string Provider, string? OptionsDigest, string? PluginBuildDigest) ParseEpDirectory(string name)
    {
        var match = EpDirPattern.Match(name);
        if (!match.Success)
        {
            return (name, null, null);
        }
        string? opt = match.Groups["opt"].Success ? match.Groups["opt"].Value : null;
        string? build = match.Groups["build"].Success ? match.Groups["build"].Value : null;
        return (match.Groups["ep"].Value, opt, build);
    }

    // Symlinks inside the cache root must not be followed into paths outside it;
    // otherwise `prune`/`clear` would delete files the user never cached.
    private static bool HasReparsePointBetween(string root, string target)
    {
        string relative = Path.GetRelativePath(root, target);
        string current = Path.GetFullPath(root);
        foreach (string segment in relative.Split(Path.DirectorySeparatorChar))
        {
            if (segment is "" or "." or "..")
            {
                continue;
            }
            current = Path.Combine(current, segment);
            try
            {
                if (File.GetAttributes(current).HasFlag(FileAttributes.ReparsePoint))
                {
                    return true;
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException)
            {
                return true;
            }
        }
        return false;
    }

    private static IEnumerable<string> SafeDirectories(string path)
    {
        try
        {
            return Directory.EnumerateDirectories(path)
                .Where(d => !File.GetAttributes(d).HasFlag(FileAttributes.ReparsePoint))
                .ToList();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return []; }
    }

    private static IEnumerable<string> SafeFiles(string path)
    {
        try
        {
            return Directory.EnumerateFiles(path)
                .Where(f => !File.GetAttributes(f).HasFlag(FileAttributes.ReparsePoint))
                .ToList();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException) { return []; }
    }
}
