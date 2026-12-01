using System.Text.Json;
using Xunit;

namespace LinML.Cli.Tests;

/// <summary>`linml run` on a model whose outputs are not float32.</summary>
public class TypedOutputCliTests
{
    [Fact]
    public async Task Run_Cpu_RequireProvider_ReportsNonFloatOutputs()
    {
        string model = CliTestHost.Fixture("typed-outputs.onnx");
        Assert.True(File.Exists(model), $"Fixture not copied to the test output: {model}");

        var (exitCode, stdout, stderr) = await Task.Run(() => CliTestHost.Run(
            "run",
            "--model", model,
            "--inputs", CliTestHost.Fixture("inputs.json"),
            "--provider", "cpu",
            "--require-provider",
            "--json"));

        Assert.True(exitCode == 0, $"exit {exitCode}: {stderr}");
        using var doc = JsonDocument.Parse(stdout);
        var outputs = doc.RootElement.GetProperty("outputs").EnumerateArray().ToArray();
        Assert.Equal(
            ["Int64", "Int32", "Float16"],
            outputs.Select(o => o.GetProperty("dataType").GetString()));
        // GetInt64 rejects a fraction or exponent, so small integers must print as integers.
        Assert.All(outputs, o => Assert.Equal(
            [1L, 2L, 3L, 4L, 5L, 6L],
            o.GetProperty("data").EnumerateArray().Select(e => e.GetInt64())));
    }
}
