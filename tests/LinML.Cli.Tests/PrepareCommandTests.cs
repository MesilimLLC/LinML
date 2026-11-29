using System.Text.Json;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>
/// `linml prepare` validation and the in-process optimize path. The quantize
/// path vendors Python packages on first use, so it is exercised manually rather
/// than in CI (network + pip dependency).
/// </summary>
public class PrepareCommandTests
{
    [Fact]
    public async Task Prepare_NoActionFlags_Returns2()
    {
        var (exitCode, _, stderr) = await Task.Run(() => CliTestHost.Run(
            "prepare",
            "--model", MissingModelPath(),
            "--output", Path.Combine(Path.GetTempPath(), "linml-prepare-none.onnx")));

        Assert.Equal(2, exitCode);
        Assert.Contains("nothing to do", stderr);
    }

    [Fact]
    public async Task Prepare_MissingModel_Returns2()
    {
        var (exitCode, _, stderr) = await Task.Run(() => CliTestHost.Run(
            "prepare",
            "--model", "/nonexistent/model.onnx",
            "--output", Path.Combine(Path.GetTempPath(), "linml-prepare-missing.onnx"),
            "--optimize", "all"));

        Assert.Equal(2, exitCode);
        Assert.Contains("not found", stderr);
    }

    [Fact]
    public async Task Prepare_UnknownOptimizeLevel_Returns2()
    {
        var (exitCode, _, stderr) = await Task.Run(() => CliTestHost.Run(
            "prepare",
            "--model", MissingModelPath(),
            "--output", Path.Combine(Path.GetTempPath(), "linml-prepare-badlevel.onnx"),
            "--optimize", "extreme"));

        Assert.Equal(2, exitCode);
        Assert.Contains("unknown --optimize level", stderr);
    }

    [Fact]
    public async Task Prepare_UnknownQuantizeMode_Returns2()
    {
        var (exitCode, _, stderr) = await Task.Run(() => CliTestHost.Run(
            "prepare",
            "--model", MissingModelPath(),
            "--output", Path.Combine(Path.GetTempPath(), "linml-prepare-badquant.onnx"),
            "--quantize", "static"));

        Assert.Equal(2, exitCode);
        Assert.Contains("unknown --quantize mode", stderr);
    }

    [Fact]
    public async Task Prepare_Optimize_WritesRunnableModel()
    {
        string model = CliTestHost.Fixture("model.onnx");
        if (!File.Exists(model))
        {
            return;
        }

        string output = Path.Combine(Path.GetTempPath(), $"linml-prepare-{Guid.NewGuid():N}.onnx");
        try
        {
            var (exitCode, _, _) = await Task.Run(() => CliTestHost.Run(
                "prepare",
                "--model", model,
                "--output", output,
                "--optimize", "extended",
                "--json"));

            Assert.Equal(0, exitCode);
            Assert.True(File.Exists(output), "prepare did not write the output model");

            // The optimized artifact must still load and produce the fixture outputs.
            string inputs = CliTestHost.Fixture("inputs.json");
            if (!File.Exists(inputs))
            {
                return;
            }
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

    [Fact]
    public async Task Prepare_Optimize_JsonReportsSteps()
    {
        string model = CliTestHost.Fixture("model.onnx");
        if (!File.Exists(model))
        {
            return;
        }

        string output = Path.Combine(Path.GetTempPath(), $"linml-prepare-{Guid.NewGuid():N}.onnx");
        try
        {
            var (exitCode, stdout, _) = await Task.Run(() => CliTestHost.Run(
                "prepare",
                "--model", model,
                "--output", output,
                "--optimize", "basic",
                "--json"));

            Assert.Equal(0, exitCode);
            using var doc = JsonDocument.Parse(stdout);
            Assert.Equal(output, doc.RootElement.GetProperty("output").GetString());
            Assert.True(doc.RootElement.GetProperty("outputBytes").GetInt64() > 0);
            Assert.Equal("optimize:ORT_ENABLE_BASIC",
                doc.RootElement.GetProperty("steps")[0].GetProperty("step").GetString());
        }
        finally
        {
            if (File.Exists(output))
            {
                File.Delete(output);
            }
        }
    }

    private static string MissingModelPath() =>
        Path.Combine(Path.GetTempPath(), $"linml-prepare-missing-{Guid.NewGuid():N}.onnx");
}
