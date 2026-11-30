using LinML.Catalog;
using Xunit;

namespace LinML.Catalog.Tests;

public sealed class EpContextCacheScannerTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"linml-cache-test-{Guid.NewGuid():N}");

    public EpContextCacheScannerTests()
    {
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { }
    }

    private string SeedArtifact(string epDir, string ort, string digest, string extension, string? sidecarJson = null)
    {
        string dir = Path.Combine(_root, "ep-context", epDir, ort);
        Directory.CreateDirectory(dir);
        string file = Path.Combine(dir, digest + extension);
        File.WriteAllBytes(file, new byte[256]);
        if (sidecarJson is not null)
        {
            File.WriteAllText(file + ".json", sidecarJson);
        }
        return file;
    }

    [Fact]
    public void ScanCache_MissingRoot_ReturnsEmpty()
    {
        var entries = EpContextCacheScanner.ScanCache(Path.Combine(_root, "nonexistent"));
        Assert.Empty(entries);
    }

    [Fact]
    public void ScanCache_FindsCompiledArtifactsAndBlobs()
    {
        string digest = new string('a', 64);
        SeedArtifact("NvTensorRTRTXExecutionProvider", "1.32.0", digest, ".compiled.onnx");
        SeedArtifact("CPUExecutionProvider", "1.31.0", new string('b', 64), ".onnx.bin");

        var entries = EpContextCacheScanner.ScanCache(_root);

        Assert.Equal(2, entries.Count);
        var compiled = entries.Single(e => e.Kind == CacheArtifactKind.CompiledArtifact);
        Assert.Equal("NvTensorRTRTXExecutionProvider", compiled.Provider);
        Assert.Null(compiled.OptionsDigest);
        Assert.Equal("1.32.0", compiled.OrtVersion);
        Assert.Equal(digest, compiled.Digest);
        Assert.Equal(256, compiled.Bytes);
        var blob = entries.Single(e => e.Kind == CacheArtifactKind.EpContextBlob);
        Assert.Equal("CPUExecutionProvider", blob.Provider);
    }

    [Fact]
    public void ScanCache_ParsesOptionsDigestFromDirectoryName()
    {
        string opt = new string('f', 64);
        SeedArtifact($"QNNExecutionProvider-opt{opt}", "1.32.0", new string('c', 64), ".compiled.onnx");

        var entry = Assert.Single(EpContextCacheScanner.ScanCache(_root));
        Assert.Equal("QNNExecutionProvider", entry.Provider);
        Assert.Equal(opt, entry.OptionsDigest);
    }

    [Fact]
    public void ScanCache_IgnoresNonArtifactFiles()
    {
        string dir = Path.Combine(_root, "ep-context", "cpu", "1.32.0");
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "notes.txt"), "not an artifact");
        File.WriteAllText(Path.Combine(dir, new string('d', 64) + ".onnx.json"), "not an artifact either");
        File.WriteAllText(Path.Combine(dir, "short.compiled.onnx"), "digest too short");

        Assert.Empty(EpContextCacheScanner.ScanCache(_root));
    }

    [Fact]
    public void Sidecar_RoundTrips()
    {
        string digest = new string('e', 64);
        string artifact = SeedArtifact("CPUExecutionProvider", "1.32.0", digest, ".compiled.onnx");

        var sidecar = new CacheSidecar
        {
            ModelPath = "/models/mnist.onnx",
            ModelDigest = new string('1', 64),
            Provider = "CPUExecutionProvider",
            OrtVersion = "1.32.0",
            Options = new Dictionary<string, string> { ["k"] = "v" },
            ArtifactBytes = 256,
            CreatedUtc = new DateTimeOffset(2026, 11, 1, 0, 0, 0, TimeSpan.Zero),
            LinmlVersion = "0.6.2",
        };
        EpContextCacheScanner.WriteSidecar(artifact, sidecar);

        var entry = Assert.Single(EpContextCacheScanner.ScanCache(_root));
        Assert.False(entry.SidecarUnreadable);
        Assert.NotNull(entry.Sidecar);
        Assert.Equal("/models/mnist.onnx", entry.Sidecar!.ModelPath);
        Assert.Equal("v", entry.Sidecar.Options!["k"]);
        Assert.Equal("0.6.2", entry.Sidecar.LinmlVersion);
    }

    [Fact]
    public void Sidecar_Unreadable_IsFlaggedNotFatal()
    {
        string artifact = SeedArtifact("CPUExecutionProvider", "1.32.0", new string('7', 64), ".compiled.onnx", "{ not json");

        var entry = Assert.Single(EpContextCacheScanner.ScanCache(_root));
        Assert.True(entry.SidecarUnreadable);
        Assert.Null(entry.Sidecar);
    }

    [Fact]
    public void DeleteArtifacts_RemovesArtifactAndSidecar_PrunesEmptyDirectories()
    {
        string artifact = SeedArtifact("CPUExecutionProvider", "1.32.0", new string('8', 64), ".compiled.onnx", "{}");
        string sibling = SeedArtifact("CPUExecutionProvider", "1.32.0", new string('9', 64), ".compiled.onnx");

        var entries = EpContextCacheScanner.ScanCache(_root);
        var target = Assert.Single(entries, e => e.Path == artifact);
        var (deleted, freed, errors) = EpContextCacheScanner.DeleteArtifacts(_root, new[] { target });

        Assert.Equal(2, deleted); // artifact + sidecar
        Assert.Equal(256, freed);
        Assert.Empty(errors);
        Assert.False(File.Exists(artifact));
        Assert.False(File.Exists(artifact + ".json"));
        Assert.True(File.Exists(sibling));
        // .ort 1.32.0 dir still holds the sibling; ep-context root must survive.
        Assert.True(Directory.Exists(Path.Combine(_root, "ep-context")));
    }

    [Fact]
    public void DeleteArtifacts_PrunesEmptiedDirectories()
    {
        SeedArtifact("CPUExecutionProvider", "1.32.0", new string('a', 64), ".compiled.onnx");
        var entries = EpContextCacheScanner.ScanCache(_root);

        EpContextCacheScanner.DeleteArtifacts(_root, entries);

        Assert.False(Directory.Exists(Path.Combine(_root, "ep-context", "CPUExecutionProvider")));
        Assert.True(Directory.Exists(Path.Combine(_root, "ep-context")));
    }

    [Fact]
    public void ScanCache_ParsesPluginBuildSuffix()
    {
        string build = new string('f', 64);
        SeedArtifact($"NvTensorRTRTXExecutionProvider-build{build}", "1.32.0", new string('a', 64), ".compiled.onnx");

        var entry = Assert.Single(EpContextCacheScanner.ScanCache(_root));
        Assert.Equal("NvTensorRTRTXExecutionProvider", entry.Provider);
        Assert.Equal(build, entry.PluginBuildDigest);
        Assert.Null(entry.OptionsDigest);
    }

    [Fact]
    public void ScanCache_ParsesOptionsAndPluginBuildSuffixTogether()
    {
        string opt = new string('1', 64);
        string build = new string('2', 64);
        SeedArtifact($"NvTensorRTRTXExecutionProvider-opt{opt}-build{build}", "1.32.0", new string('a', 64), ".compiled.onnx");

        var entry = Assert.Single(EpContextCacheScanner.ScanCache(_root));
        Assert.Equal("NvTensorRTRTXExecutionProvider", entry.Provider);
        Assert.Equal(opt, entry.OptionsDigest);
        Assert.Equal(build, entry.PluginBuildDigest);
    }

    [Fact]
    public void ScanCache_SkipsSymlinkedDirectories()
    {
        string outside = Path.Combine(_root, "outside");
        Directory.CreateDirectory(outside);
        string digest = new string('a', 64);
        string ort = Path.Combine(outside, "1.32.0");
        Directory.CreateDirectory(ort);
        File.WriteAllBytes(Path.Combine(ort, digest + ".onnx.bin"), new byte[16]);

        string link = Path.Combine(_root, "ep-context", "CPUExecutionProvider");
        Directory.CreateDirectory(Path.GetDirectoryName(link)!);
        Directory.CreateSymbolicLink(link, outside);

        Assert.Empty(EpContextCacheScanner.ScanCache(_root));
    }

    [Fact]
    public void DeleteArtifacts_RefusesThroughSymlinkedDirectories()
    {
        string outside = Path.Combine(_root, "outside");
        Directory.CreateDirectory(outside);
        string ort = Path.Combine(outside, "1.32.0");
        Directory.CreateDirectory(ort);
        string digest = new string('a', 64);
        string target = Path.Combine(ort, digest + ".onnx.bin");
        File.WriteAllBytes(target, new byte[16]);

        string link = Path.Combine(_root, "ep-context", "CPUExecutionProvider");
        Directory.CreateDirectory(Path.GetDirectoryName(link)!);
        Directory.CreateSymbolicLink(link, outside);

        var rogue = new CacheArtifact
        {
            Path = Path.Combine(link, "1.32.0", digest + ".onnx.bin"),
            Provider = "CPUExecutionProvider",
            OrtVersion = "1.32.0",
            Digest = digest,
            Kind = CacheArtifactKind.EpContextBlob,
            Bytes = 16,
            LastWriteUtc = DateTime.UtcNow,
        };

        var (deleted, _, errors) = EpContextCacheScanner.DeleteArtifacts(_root, new[] { rogue });

        Assert.Equal(0, deleted);
        Assert.Single(errors);
        Assert.True(File.Exists(target));
    }

    [Fact]
    public void DeleteArtifacts_RefusesPathsOutsideCacheRoot()
    {
        string outside = Path.Combine(_root, "outside.bin");
        File.WriteAllText(outside, "keep me");
        var rogue = new CacheArtifact
        {
            Path = outside,
            Provider = "CPUExecutionProvider",
            OrtVersion = "1.32.0",
            Digest = new string('a', 64),
            Kind = CacheArtifactKind.EpContextBlob,
            Bytes = 7,
            LastWriteUtc = DateTime.UtcNow,
        };

        var (deleted, _, errors) = EpContextCacheScanner.DeleteArtifacts(_root, new[] { rogue });

        Assert.Equal(0, deleted);
        Assert.Single(errors);
        Assert.True(File.Exists(outside));
    }
}
