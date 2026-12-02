using System.Text.Json;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>`linml run --json` says whether a compiled artifact was involved.</summary>
[Collection("WslProbe")]
public class ArtifactUseCliTests
{
    [Fact]
    public async Task Run_Json_ReportsNone_WhenNothingIsCached()
    {
        string cache = Directory.CreateTempSubdirectory("linml-run-artifact-").FullName;
        string? before = Environment.GetEnvironmentVariable("XDG_CACHE_HOME");
        try
        {
            Environment.SetEnvironmentVariable("XDG_CACHE_HOME", cache);
            var (exitCode, stdout, stderr) = await Task.Run(() => CliTestHost.Run(
                "run",
                "--model", CliTestHost.Fixture("model.onnx"),
                "--inputs", CliTestHost.Fixture("inputs.json"),
                "--provider", "cpu",
                "--json"));

            Assert.True(exitCode == 0, $"exit {exitCode}: {stderr}");
            using var doc = JsonDocument.Parse(stdout);
            Assert.Equal("none", doc.RootElement.GetProperty("artifactUse").GetString());
        }
        finally
        {
            Environment.SetEnvironmentVariable("XDG_CACHE_HOME", before);
            try { Directory.Delete(cache, recursive: true); } catch (IOException) { }
        }
    }
}
