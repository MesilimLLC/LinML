using System.Text.Json;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>
/// `linml probe` verdict shape: each provider row carries both the inference
/// verdict and the AOT compile verdict. Runs in the WslProbe collection because
/// XDG_CACHE_HOME is redirected process-wide to keep the probe cache hermetic.
/// </summary>
[Collection("WslProbe")]
public class ProbeCommandTests
{
    [Fact]
    public async Task Probe_Cpu_RowCarriesCompileVerdict()
    {
        string xdg = Path.Combine(Path.GetTempPath(), "linml-probe-test-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(xdg);
        string? before = Environment.GetEnvironmentVariable("XDG_CACHE_HOME");
        try
        {
            Environment.SetEnvironmentVariable("XDG_CACHE_HOME", xdg);
            var (exitCode, stdout, _) = await Task.Run(() => CliTestHost.Run(
                "probe", "--provider", "cpu", "--json"));

            // cpu always runs the fixture; probe exits 0 when nothing fails.
            Assert.Equal(0, exitCode);
            using var doc = JsonDocument.Parse(stdout);
            var row = doc.RootElement[0];
            Assert.Equal("cpu", row.GetProperty("provider").GetString());
            Assert.Equal("pass", row.GetProperty("status").GetString());
            // cpu has no compile API: the compile verdict must be the capability
            // verdict, never a failure or a pass.
            Assert.Equal("unsupported", row.GetProperty("compileStatus").GetString());
            Assert.Contains("EP does not support AOT compilation", row.GetProperty("compileDetail").GetString());
        }
        finally
        {
            Environment.SetEnvironmentVariable("XDG_CACHE_HOME", before);
            try { Directory.Delete(xdg, recursive: true); } catch { /* best effort */ }
        }
    }
}
