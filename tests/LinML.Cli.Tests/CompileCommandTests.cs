using LinML.Catalog;
using LinML.Contracts;
using LinML.Runtime.Onnx;
using System.Text.Json;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>
/// `linml compile` verdict semantics: an EP without a compile API reports
/// unsupported, and --allow-partial keeps that verdict honest: when nothing was
/// compiled there is no artifact to accept, so none is written.
/// </summary>
public class CompileCommandTests
{
    [Fact]
    public async Task Compile_Cpu_ReportsUnsupported()
    {
        string model = CliTestHost.Fixture("model.onnx");
        if (!File.Exists(model))
        {
            return;
        }

        string output = Path.Combine(Path.GetTempPath(), $"linml-compile-{Guid.NewGuid():N}.onnx");
        try
        {
            var (exitCode, _, _) = await Task.Run(() => CliTestHost.Run(
                "compile",
                "--model", model,
                "--provider", "cpu",
                "--output", output,
                "--json"));

            Assert.Equal(1, exitCode);
            Assert.False(File.Exists(output), "unsupported compile must not leave an artifact");
        }
        finally
        {
            if (File.Exists(output))
            {
                File.Delete(output);
            }
        }
    }

    [Fact]
    public async Task Compile_CpuAllowPartial_NothingCompiled_WritesNoArtifact()
    {
        string model = CliTestHost.Fixture("model.onnx");
        if (!File.Exists(model))
        {
            return;
        }

        string output = Path.Combine(Path.GetTempPath(), $"linml-compile-{Guid.NewGuid():N}.onnx");
        try
        {
            var (exitCode, stdout, _) = await Task.Run(() => CliTestHost.Run(
                "compile",
                "--model", model,
                "--provider", "cpu",
                "--output", output,
                "--allow-partial",
                "--json"));

            // Nothing was compiled, so --allow-partial has no partial artifact to accept:
            // the verdict matches strict mode. A "passthrough artifact" is not left behind
            // (for TensorRT it is not even loadable, and every later run would reject it).
            Assert.Equal(1, exitCode);
            Assert.False(File.Exists(output), "--allow-partial wrote an artifact although nothing was compiled");

            using var doc = JsonDocument.Parse(stdout);
            var row = doc.RootElement[0];
            Assert.False(row.GetProperty("success").GetBoolean());
            Assert.True(row.GetProperty("unsupported").GetBoolean());
            Assert.Equal(0, row.GetProperty("artifactBytes").GetInt64());
            string detail = row.GetProperty("detail").GetString() ?? "";
            Assert.Contains("no artifact written", detail);
            Assert.DoesNotContain("passthrough", detail);
        }
        finally
        {
            if (File.Exists(output))
            {
                File.Delete(output);
            }
        }
    }
}

public class CompileVerifyOptionTests
{
    // --verify loads the artifact a compile produced. When nothing was compiled there is
    // no artifact, so the verdict is the same as without the flag and nothing was verified.
    [Fact]
    public async Task Compile_CpuAllowPartialVerify_NothingCompiled_ReportsNoArtifactAndNotVerified()
    {
        string model = CliTestHost.Fixture("model.onnx");
        if (!File.Exists(model))
        {
            return;
        }

        string output = Path.Combine(Path.GetTempPath(), $"linml-compile-{Guid.NewGuid():N}.onnx");
        try
        {
            var (exitCode, stdout, _) = await Task.Run(() => CliTestHost.Run(
                "compile", "--model", model, "--provider", "cpu", "--output", output,
                "--allow-partial", "--verify", "--json"));

            Assert.Equal(1, exitCode);
            Assert.False(File.Exists(output));

            using var doc = JsonDocument.Parse(stdout);
            var row = doc.RootElement[0];
            Assert.False(row.GetProperty("success").GetBoolean());
            Assert.True(row.GetProperty("unsupported").GetBoolean());
            Assert.False(row.GetProperty("verified").GetBoolean());
            Assert.Contains("no artifact written", row.GetProperty("detail").GetString());
        }
        finally
        {
            if (File.Exists(output))
            {
                File.Delete(output);
            }
        }
    }
}

/// <summary>
/// Artifacts that earlier versions cached for a compile that produced no EPContext node.
/// Runs in the WslProbe collection because XDG_CACHE_HOME is redirected process-wide.
/// </summary>
[Collection("WslProbe")]
public sealed class CompileStaleArtifactTests : IDisposable
{
    private readonly string _xdg = Path.Combine(Path.GetTempPath(), "linml-compile-stale-" + Guid.NewGuid().ToString("N"));
    private readonly string? _xdgBefore = Environment.GetEnvironmentVariable("XDG_CACHE_HOME");

    public CompileStaleArtifactTests()
    {
        Directory.CreateDirectory(_xdg);
        Environment.SetEnvironmentVariable("XDG_CACHE_HOME", _xdg);
    }

    public void Dispose()
    {
        Environment.SetEnvironmentVariable("XDG_CACHE_HOME", _xdgBefore);
        try { Directory.Delete(_xdg, recursive: true); } catch { /* best effort */ }
    }

    /// <summary>
    /// What a pre-fix `compile --allow-partial` left at the cpu cache key: the model with
    /// no EPContext node, plus its sidecar.
    /// </summary>
    private static string SeedStaleArtifact(string model)
    {
        string stale = EpContextCache.CompiledModelPath(
            EpContextCache.CacheRoot(), ProviderId.Cpu.Value, OnnxRuntimeDiagnostics.GetRuntimeVersion(),
            EpContextCache.ModelDigest(model), options: null);
        Directory.CreateDirectory(Path.GetDirectoryName(stale)!);
        File.Copy(model, stale);
        File.WriteAllText(stale + ".json", "{}");
        return stale;
    }

    [Fact]
    public async Task Compile_CpuAllowPartial_NothingCompiled_RemovesStalePassthroughArtifactAtItsKey()
    {
        string model = CliTestHost.Fixture("model.onnx");
        if (!File.Exists(model))
        {
            return;
        }

        string stale = SeedStaleArtifact(model);

        // A neighbouring entry for another model must survive.
        string neighbour = Path.Combine(Path.GetDirectoryName(stale)!, new string('c', 64) + ".compiled.onnx");
        File.WriteAllBytes(neighbour, [1, 2, 3]);

        var (exitCode, _, _) = await Task.Run(() => CliTestHost.Run(
            "compile", "--model", model, "--provider", "cpu", "--allow-partial", "--json"));

        Assert.Equal(1, exitCode);
        Assert.False(File.Exists(stale), "the stale passthrough artifact is still cached");
        Assert.False(File.Exists(stale + ".json"), "the stale artifact's sidecar is still cached");
        Assert.True(File.Exists(neighbour), "an unrelated cache entry was deleted");
    }

    // Only the mode that used to write these files cleans them up: a strict compile is a
    // capability check, and the session factory already ignores the stale file.
    [Fact]
    public async Task Compile_CpuStrict_LeavesStalePassthroughArtifactInPlace()
    {
        string model = CliTestHost.Fixture("model.onnx");
        if (!File.Exists(model))
        {
            return;
        }

        string stale = SeedStaleArtifact(model);

        var (exitCode, _, _) = await Task.Run(() => CliTestHost.Run(
            "compile", "--model", model, "--provider", "cpu", "--json"));

        Assert.Equal(1, exitCode);
        Assert.True(File.Exists(stale), "a strict compile removed a cached artifact");
        Assert.True(File.Exists(stale + ".json"), "a strict compile removed a cached sidecar");
    }

    // An explicit --output means the cache key is not in play at all.
    [Fact]
    public async Task Compile_CpuAllowPartial_WithOutput_LeavesCachedArtifactInPlace()
    {
        string model = CliTestHost.Fixture("model.onnx");
        if (!File.Exists(model))
        {
            return;
        }

        string stale = SeedStaleArtifact(model);
        string output = Path.Combine(_xdg, "explicit.onnx");

        var (exitCode, _, _) = await Task.Run(() => CliTestHost.Run(
            "compile", "--model", model, "--provider", "cpu", "--allow-partial", "--output", output, "--json"));

        Assert.Equal(1, exitCode);
        Assert.False(File.Exists(output));
        Assert.True(File.Exists(stale), "compile with --output removed a cached artifact");
    }
}
