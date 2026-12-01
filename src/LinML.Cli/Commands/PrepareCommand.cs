using LinML.Catalog;
using LinML.Runtime.Onnx;
using Microsoft.ML.OnnxRuntime;
using System.CommandLine;
using System.Text.Json;

namespace LinML.Cli.Commands;

/// <summary>
/// `linml prepare` — model preparation ahead of compile or execution: ORT graph
/// optimization plus optional dynamic weight quantization. This is the input
/// side of the AOT story: NPU-class providers compile meaningfully only on
/// prepared (quantized, statically-shaped) models.
/// </summary>
public static class PrepareCommand
{
    public static Command Create(Microsoft.Extensions.DependencyInjection.ServiceProvider _, Option<bool> jsonOption)
    {
        var command = new Command("prepare", "Prepare a model for compile or inference (optimize, quantize)");

        var modelOption = new Option<string>("--model") { Description = "Path to the ONNX model file", Required = true };
        var outputOption = new Option<string>("--output") { Description = "Prepared model path", Required = true };
        var optimizeOption = new Option<string?>("--optimize") { Description = "ORT graph optimization level: basic, extended, or all" };
        var quantizeOption = new Option<string?>("--quantize") { Description = "Weight quantization: dynamic (int8, no calibration data needed)" };

        command.Options.Add(modelOption);
        command.Options.Add(outputOption);
        command.Options.Add(optimizeOption);
        command.Options.Add(quantizeOption);

        command.SetAction((parseResult, cancellationToken) => ExecuteAsync(
            parseResult.GetValue(modelOption)!,
            parseResult.GetValue(outputOption)!,
            parseResult.GetValue(optimizeOption),
            parseResult.GetValue(quantizeOption),
            parseResult.GetValue(jsonOption),
            cancellationToken));

        return command;
    }

    private static async Task<int> ExecuteAsync(
        string model,
        string output,
        string? optimizeArg,
        string? quantizeArg,
        bool json,
        CancellationToken cancellationToken)
    {
        GraphOptimizationLevel? level;
        bool quantize;
        try
        {
            level = ParseOptimizeLevel(optimizeArg);
            quantize = ParseQuantizeMode(quantizeArg);
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 2;
        }
        if (level is null && !quantize)
        {
            Console.Error.WriteLine("Error: nothing to do; pass --optimize <basic|extended|all> and/or --quantize dynamic");
            return 2;
        }
        if (!File.Exists(model))
        {
            Console.Error.WriteLine($"Error: Model file not found: {model}");
            return 2;
        }

        try
        {
            var steps = await RunStepsAsync(model, output, level, quantize, cancellationToken)
                .ConfigureAwait(false);
            WriteReport(model, output, steps, json);
            return 0;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 1;
        }
    }

    private static GraphOptimizationLevel? ParseOptimizeLevel(string? value) =>
        value?.ToLowerInvariant() switch
        {
            null => null,
            "basic" => GraphOptimizationLevel.ORT_ENABLE_BASIC,
            "extended" => GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
            "all" => GraphOptimizationLevel.ORT_ENABLE_ALL,
            _ => throw new ArgumentException($"unknown --optimize level '{value}' (expected basic, extended, or all)"),
        };

    private static bool ParseQuantizeMode(string? value) =>
        value?.ToLowerInvariant() switch
        {
            null => false,
            "dynamic" => true,
            _ => throw new ArgumentException($"unknown --quantize mode '{value}' (expected dynamic)"),
        };

    private static async Task<List<(string Step, long Ms)>> RunStepsAsync(
        string model,
        string output,
        GraphOptimizationLevel? level,
        bool quantize,
        CancellationToken cancellationToken)
    {
        var steps = new List<(string Step, long Ms)>();
        string source = model;
        // Each step writes a temp sibling that is moved into place only on
        // success, so a failed prepare never leaves a partial output file.
        string tempOutput = Path.ChangeExtension(output, $"tmp-{Guid.NewGuid():N}.onnx");
        try
        {
            string outputDirectory = Path.GetDirectoryName(Path.GetFullPath(output))!;
            Directory.CreateDirectory(outputDirectory);

            if (level is { } optimizationLevel)
            {
                var start = System.Diagnostics.Stopwatch.GetTimestamp();
                string optimizeOut = quantize ? Path.ChangeExtension(output, $"opt-{Guid.NewGuid():N}.onnx") : tempOutput;
                OnnxModelOptimizer.Optimize(source, optimizeOut, optimizationLevel);
                source = optimizeOut;
                steps.Add(("optimize:" + optimizationLevel, (long)System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds));
            }
            if (quantize)
            {
                var start = System.Diagnostics.Stopwatch.GetTimestamp();
                await PythonOnnxTooling.QuantizeDynamicAsync(
                    ExecutionProviderCatalog.DefaultInstallRoot, source, tempOutput, cancellationToken)
                    .ConfigureAwait(false);
                steps.Add(("quantize:dynamic", (long)System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMilliseconds));
            }
            File.Move(tempOutput, output, overwrite: true);
        }
        finally
        {
            TryDelete(tempOutput);
            if (!string.Equals(source, model, StringComparison.Ordinal))
            {
                TryDelete(source);
            }
        }

        return steps;
    }

    private static void WriteReport(string model, string output, List<(string Step, long Ms)> steps, bool json)
    {
        long bytes = new FileInfo(output).Length;
        if (json)
        {
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                model,
                output,
                steps = steps.Select(s => new { step = s.Step, durationMs = s.Ms }),
                outputBytes = bytes,
            }));
            return;
        }

        foreach (var (step, ms) in steps)
        {
            Console.WriteLine($"{step,-20} {ms}ms");
        }
        Console.WriteLine($"prepared {output} ({bytes} bytes)");
    }

    private static void TryDelete(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
        }
    }
}
