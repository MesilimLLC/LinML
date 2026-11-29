using LinML.Catalog;
using LinML.Contracts;
using LinML.Runtime.Onnx;
using System.CommandLine;
using System.Text.Json;

namespace LinML.Cli.Commands;

/// <summary>
/// `linml compile` — ahead-of-time compile a model for an execution provider.
/// With no `--provider`, compiles for every known provider in turn and reports
/// the matrix: a compile failure is the strongest provider-compatibility signal
/// available without executing the model.
/// </summary>
public static class CompileCommand
{
    public static Command Create(Microsoft.Extensions.DependencyInjection.ServiceProvider provider, Option<bool> jsonOption)
    {
        var command = new Command("compile", "Compile a model ahead-of-time for an execution provider");

        var modelOption = new Option<string>("--model") { Description = "Path to the ONNX model file", Required = true };
        var providerOption = new Option<string?>("--provider") { Description = "Target provider (cpu, cuda, trt-rtx, openvino, qnn, migraphx). Omit for the full matrix." };
        var outputOption = new Option<string?>("--output") { Description = "Compiled artifact path (default: cache-keyed location)" };
        var epOptionOption = new Option<string[]>("--ep-option") { Description = "Provider option: key=value or provider:key=value (repeatable)" };
        var epLibraryOption = new Option<string[]>("--ep-library") { Description = "Plugin EP library as name=path (repeatable)" };

        command.Options.Add(modelOption);
        command.Options.Add(providerOption);
        command.Options.Add(outputOption);
        command.Options.Add(epOptionOption);
        command.Options.Add(epLibraryOption);

        command.SetAction(parseResult =>
        {
            var model = parseResult.GetValue(modelOption)!;
            var providerName = parseResult.GetValue(providerOption);
            var output = parseResult.GetValue(outputOption);
            var epOptionArgs = parseResult.GetValue(epOptionOption) ?? [];
            var epLibraryArgs = parseResult.GetValue(epLibraryOption) ?? [];
            var json = parseResult.GetValue(jsonOption);

            if (!File.Exists(model))
            {
                Console.Error.WriteLine($"Error: Model file not found: {model}");
                return 2;
            }

            // Matrix mode compiles one artifact per provider; a single --output path
            // would be overwritten by each iteration and only the last one survived.
            if (output is not null && providerName is null)
            {
                Console.Error.WriteLine("Error: --output requires --provider (matrix mode writes one artifact per provider)");
                return 2;
            }

            try
            {
                var epOptions = ProviderArgs.ParseEpOptions(epOptionArgs);
                // Vendored resolution is provider-specific: it discovers the right
                // plugin variant (e.g. the WSL2-patched trt-rtx build) and preloads
                // bundled dependency libraries only for the requested provider, so it
                // must run per target inside the loop, exactly like `linml run`.

                string modelDigest = EpContextCache.ModelDigest(model);
                string ortVersion = OnnxRuntimeDiagnostics.GetRuntimeVersion();

                var targets = new List<ProviderId>();
                if (providerName is not null)
                {
                    var p = ProviderArgs.ParseProvider(providerName);
                    if (p is null)
                    {
                        Console.Error.WriteLine($"Error: Unknown provider: {providerName}");
                        return 2;
                    }
                    targets.Add(p);
                }
                else
                {
                    foreach (string name in new[] { "cpu", "cuda", "trt", "trt-rtx", "openvino", "qnn", "migraphx" })
                    {
                        var p = ProviderArgs.ParseProvider(name);
                        if (p is not null)
                        {
                            targets.Add(p);
                        }
                    }
                }

                var results = new List<(string Provider, bool Success, string Detail, long Ms, long Bytes)>();
                bool anySuccess = false;
                foreach (var target in targets)
                {
                    var scopedOptions = ProviderArgs.OptionsForProvider(epOptions, target);
                    string artifact = output ?? EpContextCache.CompiledModelPath(
                        CacheRoot(), target.Value, ortVersion, modelDigest, scopedOptions);
                    OnnxCompiler.CompileOutcome outcome;
                    try
                    {
                        var epLibraries = ProviderArgs.RegisterEpLibraries(
                            ProviderArgs.ResolveEpLibraries(epLibraryArgs, target),
                            epLibraryArgs, requiredProvider: target);
                        outcome = OnnxCompiler.CompileForProvider(
                            model, target, artifact, scopedOptions, epLibraries);
                        // The artifact key derives from a digest of the model taken
                        // before compilation while the compiler reads the file again.
                        // If the file changed in between, the artifact would be valid
                        // content keyed to the wrong digest and would silently serve
                        // the wrong weights, so discard it and report failure.
                        if (outcome.Success && output is null
                            && !string.Equals(EpContextCache.ModelDigest(model), modelDigest, StringComparison.Ordinal))
                        {
                            TryDelete(artifact);
                            outcome = new OnnxCompiler.CompileOutcome(
                                false, "model file changed during compilation; artifact discarded", outcome.Duration, 0);
                        }
                    }
                    catch (Exception ex) when (ex is not OperationCanceledException)
                    {
                        // A provider whose plugin library or its dependencies are absent
                        // on this host is a matrix entry, not a fatal error.
                        outcome = new OnnxCompiler.CompileOutcome(false, ex.Message, TimeSpan.Zero, 0);
                    }
                    string detail = outcome.Success
                        ? $"compiled in {outcome.Duration.TotalMilliseconds:F0}ms, {outcome.ArtifactBytes} bytes -> {artifact}"
                        : outcome.ErrorMessage ?? "compile failed";
                    results.Add((target.Value, outcome.Success, detail, (long)outcome.Duration.TotalMilliseconds, outcome.ArtifactBytes));
                    anySuccess |= outcome.Success;
                }

                if (json)
                {
                    Console.WriteLine(JsonSerializer.Serialize(results.Select(r => new
                    {
                        provider = r.Provider,
                        success = r.Success,
                        detail = r.Detail,
                        durationMs = r.Ms,
                        artifactBytes = r.Bytes
                    })));
                }
                else
                {
                    foreach (var r in results)
                    {
                        Console.WriteLine($"{r.Provider,-12} {(r.Success ? "compiled" : "failed"),-9} {r.Detail}");
                    }
                }

                // With a single explicit provider the exit code is the verdict; in matrix
                // mode success means at least one provider compiled the model.
                return anySuccess ? 0 : 1;
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"Error: {ex.Message}");
                return 1;
            }
        });

        return command;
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
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    private static string CacheRoot() =>
        Path.Combine(
            Environment.GetEnvironmentVariable("XDG_CACHE_HOME") is { Length: > 0 } xdg
                ? xdg
                : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache"),
            "linml");
}
