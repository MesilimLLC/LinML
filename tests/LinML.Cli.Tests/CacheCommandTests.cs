using System.Text.Json;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>
/// `linml cache` tests. Each test seeds a private cache root and passes it via
/// --cache-root, so the real user cache is never touched.
/// </summary>
public sealed class CacheCommandTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"linml-cache-cli-test-{Guid.NewGuid():N}");

    public CacheCommandTests()
    {
        Directory.CreateDirectory(_root);
    }

    public void Dispose()
    {
        try { Directory.Delete(_root, recursive: true); } catch (IOException) { }
    }

    private string SeedCompiledArtifact(string epDir, string ort, string digest, string? modelPath = "/models/mnist.onnx")
    {
        string dir = Path.Combine(_root, "ep-context", epDir, ort);
        Directory.CreateDirectory(dir);
        string file = Path.Combine(dir, digest + ".compiled.onnx");
        File.WriteAllBytes(file, new byte[512]);
        if (modelPath is not null)
        {
            File.WriteAllText(file + ".json", JsonSerializer.Serialize(new
            {
                schemaVersion = 1,
                modelPath,
                modelDigest = digest,
                provider = epDir,
                ortVersion = ort,
                artifactBytes = 512L,
                createdUtc = DateTimeOffset.UtcNow,
                linmlVersion = "0.6.2",
            }));
        }
        return file;
    }

    private string SeedBlob(string epDir, string ort, string digest)
    {
        string dir = Path.Combine(_root, "ep-context", epDir, ort);
        Directory.CreateDirectory(dir);
        string file = Path.Combine(dir, digest + ".onnx.bin");
        File.WriteAllBytes(file, new byte[128]);
        return file;
    }

    [Fact]
    public void List_EmptyCache_PrintsEmptyMessage()
    {
        var (exitCode, stdout, _) = CliTestHost.Run("cache", "list", "--cache-root", _root);
        Assert.Equal(0, exitCode);
        Assert.Contains("empty", stdout, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void List_Json_ReportsEntriesAndTotals()
    {
        SeedCompiledArtifact("NvTensorRTRTXExecutionProvider", "1.32.0", new string('a', 64));
        SeedBlob("CPUExecutionProvider", "1.32.0", new string('b', 64));

        var (exitCode, stdout, _) = CliTestHost.Run("cache", "list", "--cache-root", _root, "--json");

        Assert.Equal(0, exitCode);
        using var doc = JsonDocument.Parse(stdout);
        Assert.Equal(2, doc.RootElement.GetProperty("count").GetInt32());
        Assert.Equal(640, doc.RootElement.GetProperty("totalBytes").GetInt64());
        var compiled = doc.RootElement.GetProperty("entries").EnumerateArray()
            .Single(e => e.GetProperty("kind").GetString() == "compiled");
        Assert.Equal("NvTensorRTRTXExecutionProvider", compiled.GetProperty("provider").GetString());
        Assert.Equal("ok", compiled.GetProperty("sidecar").GetString());
        Assert.Equal("/models/mnist.onnx", compiled.GetProperty("modelPath").GetString());
    }

    [Fact]
    public void List_FilterByProviderAlias_MatchesRawEpName()
    {
        SeedCompiledArtifact("NvTensorRTRTXExecutionProvider", "1.32.0", new string('a', 64));
        SeedBlob("CPUExecutionProvider", "1.32.0", new string('b', 64));

        var (exitCode, stdout, _) = CliTestHost.Run("cache", "list", "--cache-root", _root, "--provider", "cpu", "--json");

        Assert.Equal(0, exitCode);
        using var doc = JsonDocument.Parse(stdout);
        Assert.Equal(1, doc.RootElement.GetProperty("count").GetInt32());
        Assert.Equal("CPUExecutionProvider", doc.RootElement.GetProperty("entries")[0].GetProperty("provider").GetString());
    }

    [Fact]
    public void Prune_WithoutFilter_Exits2()
    {
        var (exitCode, _, stderr) = CliTestHost.Run("cache", "prune", "--cache-root", _root, "--yes");
        Assert.Equal(2, exitCode);
        Assert.Contains("--older-than", stderr);
    }

    [Fact]
    public void Prune_NegativeAge_Exits2()
    {
        var (exitCode, _, stderr) = CliTestHost.Run("cache", "prune", "--cache-root", _root, "--older-than", "-1", "--yes");
        Assert.Equal(2, exitCode);
        Assert.Contains("--older-than", stderr);
    }

    [Fact]
    public void Prune_JsonWithoutYesOrDryRun_Exits2()
    {
        var (exitCode, _, stderr) = CliTestHost.Run("cache", "prune", "--cache-root", _root, "--older-than", "0", "--json");
        Assert.Equal(2, exitCode);
        Assert.Contains("--yes", stderr);
    }

    [Fact]
    public void Prune_DryRun_DeletesNothing()
    {
        string artifact = SeedBlob("CPUExecutionProvider", "1.32.0", new string('c', 64));

        var (exitCode, stdout, _) = CliTestHost.Run("cache", "prune", "--cache-root", _root, "--older-than", "0", "--dry-run");

        Assert.Equal(0, exitCode);
        Assert.Contains("dry-run", stdout);
        Assert.True(File.Exists(artifact));
    }

    [Fact]
    public void Prune_OlderThan_OnlyDeletesOldArtifacts()
    {
        string oldFile = SeedBlob("CPUExecutionProvider", "1.32.0", new string('d', 64));
        string newFile = SeedBlob("CPUExecutionProvider", "1.32.0", new string('e', 64));
        File.SetLastWriteTimeUtc(oldFile, DateTime.UtcNow.AddDays(-30));

        var (exitCode, _, _) = CliTestHost.Run("cache", "prune", "--cache-root", _root, "--older-than", "7", "--yes");

        Assert.Equal(0, exitCode);
        Assert.False(File.Exists(oldFile));
        Assert.True(File.Exists(newFile));
    }

    [Fact]
    public void Prune_ProviderFilter_OnlyDeletesMatchingArtifacts()
    {
        string cpu = SeedBlob("CPUExecutionProvider", "1.32.0", new string('f', 64));
        string trt = SeedCompiledArtifact("NvTensorRTRTXExecutionProvider", "1.32.0", new string('1', 64));
        string trtSidecar = trt + ".json";

        var (exitCode, _, _) = CliTestHost.Run("cache", "prune", "--cache-root", _root, "--provider", "cpu", "--older-than", "0", "--yes");

        Assert.Equal(0, exitCode);
        Assert.False(File.Exists(cpu));
        Assert.True(File.Exists(trt));
        Assert.True(File.Exists(trtSidecar));
    }

    [Fact]
    public void Clear_Yes_DeletesEverythingIncludingSidecars()
    {
        string compiled = SeedCompiledArtifact("NvTensorRTRTXExecutionProvider", "1.32.0", new string('2', 64));
        string blob = SeedBlob("CPUExecutionProvider", "1.32.0", new string('3', 64));

        var (exitCode, _, _) = CliTestHost.Run("cache", "clear", "--cache-root", _root, "--yes");

        Assert.Equal(0, exitCode);
        Assert.False(File.Exists(compiled));
        Assert.False(File.Exists(compiled + ".json"));
        Assert.False(File.Exists(blob));
    }

    [Fact]
    public void Provider_WhitespaceValue_ListExits2()
    {
        var (exitCode, _, stderr) = CliTestHost.Run("cache", "list", "--cache-root", _root, "--provider", "   ");
        Assert.Equal(2, exitCode);
        Assert.Contains("--provider", stderr);
    }

    [Fact]
    public void Provider_WhitespaceValue_PruneExits2()
    {
        var (exitCode, _, stderr) = CliTestHost.Run("cache", "prune", "--cache-root", _root, "--provider", "   ", "--older-than", "0", "--yes");
        Assert.Equal(2, exitCode);
        Assert.Contains("--provider", stderr);
    }

    [Fact]
    public void Provider_UnknownName_Exits2()
    {
        var (exitCode, _, stderr) = CliTestHost.Run("cache", "list", "--cache-root", _root, "--provider", "cudea");
        Assert.Equal(2, exitCode);
        Assert.Contains("Unknown provider", stderr);
    }

    [Fact]
    public void Prune_ProviderWhitespace_DoesNotDeleteEverything()
    {
        string blob = SeedBlob("CPUExecutionProvider", "1.32.0", new string('7', 64));

        var (exitCode, _, _) = CliTestHost.Run("cache", "prune", "--cache-root", _root, "--provider", "  ", "--yes");

        Assert.Equal(2, exitCode);
        Assert.True(File.Exists(blob));
    }

    [Fact]
    public void ConfirmDeletion_RequiresAffirmativeAnswer()
    {
        using var output = new StringWriter();

        Assert.True(LinML.Cli.Commands.CacheCommand.ConfirmDeletion(2, 2048, new StringReader("yes\n"), output));
        Assert.True(LinML.Cli.Commands.CacheCommand.ConfirmDeletion(2, 2048, new StringReader("Y\n"), output));
        Assert.False(LinML.Cli.Commands.CacheCommand.ConfirmDeletion(2, 2048, new StringReader("no\n"), output));
        Assert.False(LinML.Cli.Commands.CacheCommand.ConfirmDeletion(2, 2048, new StringReader("\n"), output));
        Assert.False(LinML.Cli.Commands.CacheCommand.ConfirmDeletion(2, 2048, new StringReader(""), output));
    }
}
