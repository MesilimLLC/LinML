using System.Text.Json;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>
/// `linml compile` verdict semantics: an EP without a compile API reports
/// unsupported, and --allow-partial keeps that verdict honest while still
/// writing the passthrough artifact (CPU fallback inside the artifact).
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
    public async Task Compile_CpuAllowPartial_WritesPassthroughArtifact_RunsOnCpu()
    {
        string model = CliTestHost.Fixture("model.onnx");
        string inputs = CliTestHost.Fixture("inputs.json");
        if (!File.Exists(model) || !File.Exists(inputs))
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

            Assert.Equal(0, exitCode);
            Assert.True(File.Exists(output), "--allow-partial did not write the passthrough artifact");

            using var doc = JsonDocument.Parse(stdout);
            var row = doc.RootElement[0];
            Assert.True(row.GetProperty("success").GetBoolean());
            Assert.True(row.GetProperty("unsupported").GetBoolean());

            // The passthrough artifact must still load: uncompiled nodes execute
            // on CPU fallback inside the artifact.
            var (runExit, runOut, _) = await Task.Run(() => CliTestHost.Run(
                "run",
                "--model", output,
                "--inputs", inputs,
                "--provider", "cpu",
                "--json"));
            Assert.Equal(0, runExit);
            Assert.Contains("11", runOut);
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
