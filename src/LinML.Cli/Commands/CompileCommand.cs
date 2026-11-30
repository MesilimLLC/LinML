using LinML.Catalog;
using LinML.Contracts;
using LinML.Runtime.Onnx;
using System.CommandLine;
using System.Reflection;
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
    private static readonly string[] MatrixProviders = ["cpu", "cuda", "trt", "trt-rtx", "openvino", "qnn", "migraphx"];

    private sealed record MatrixRow(string Provider, bool Success, string Detail, long Ms, long Bytes, bool Unsupported);

    public static Command Create(Microsoft.Extensions.DependencyInjection.ServiceProvider _, Option<bool> jsonOption)
    {
        var command = new Command("compile", "Compile a model ahead-of-time for an execution provider");

        var modelOption = new Option<string>("--model") { Description = "Path to the ONNX model file", Required = true };
        var providerOption = new Option<string?>("--provider") { Description = "Target provider (cpu, cuda, trt, trt-rtx, openvino, qnn, migraphx). Omit for the full matrix." };
        var outputOption = new Option<string?>("--output") { Description = "Compiled artifact path (default: cache-keyed location)" };
        var epOptionOption = new Option<string[]>("--ep-option") { Description = "Provider option: key=value or provider:key=value (repeatable)" };
        var epLibraryOption = new Option<string[]>("--ep-library") { Description = "Plugin EP library as name=path (repeatable)" };
        var allowPartialOption = new Option<bool>("--allow-partial") { Description = "Allow a partially compiled artifact: subgraphs the provider cannot compile stay on CPU fallback inside the artifact" };

        command.Options.Add(modelOption);
        command.Options.Add(providerOption);
        command.Options.Add(outputOption);
        command.Options.Add(epOptionOption);
        command.Options.Add(epLibraryOption);
        command.Options.Add(allowPartialOption);

        command.SetAction(parseResult => Execute(
            parseResult.GetValue(modelOption)!,
            parseResult.GetValue(providerOption),
            parseResult.GetValue(outputOption),
            parseResult.GetValue(epOptionOption) ?? [],
            parseResult.GetValue(epLibraryOption) ?? [],
            parseResult.GetValue(allowPartialOption),
            parseResult.GetValue(jsonOption)));

        return command;
    }

    private static int Execute(
        string model,
        string? providerName,
        string? output,
        string[] epOptionArgs,
        string[] epLibraryArgs,
        bool allowPartial,
        bool json)
    {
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

        List<ProviderId>? targets;
        IReadOnlyDictionary<string, string> epOptions;
        try
        {
            targets = ResolveTargets(providerName);
            if (targets is null)
            {
                Console.Error.WriteLine($"Error: Unknown provider: {providerName}");
                return 2;
            }

            epOptions = ProviderArgs.ParseEpOptions(epOptionArgs);
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 2;
        }

        try
        {
            string ortVersion = OnnxRuntimeDiagnostics.GetRuntimeVersion();

            var rows = new List<MatrixRow>();
            foreach (var target in targets)
            {
                rows.Add(CompileTarget(model, target, output, ortVersion, epOptions, epLibraryArgs, allowPartial, matrix: providerName is null));
            }

            WriteRows(rows, json);

            // With a single explicit provider the exit code is the verdict; in matrix
            // mode success means at least one provider compiled the model.
            return rows.Any(r => r.Success) ? 0 : 1;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Error: {ex.Message}");
            return 1;
        }
    }

    /// <summary>
    /// The single requested provider, or the full matrix. Returns null for an unknown
    /// provider name.
    /// </summary>
    private static List<ProviderId>? ResolveTargets(string? providerName)
    {
        var targets = new List<ProviderId>();
        if (providerName is not null)
        {
            var p = ProviderArgs.ParseProvider(providerName);
            if (p is null)
            {
                return null;
            }
            targets.Add(p);
            return targets;
        }

        foreach (string name in MatrixProviders)
        {
            var p = ProviderArgs.ParseProvider(name);
            if (p is not null)
            {
                targets.Add(p);
            }
        }
        return targets;
    }

    /// <summary>
    /// Compiles the model for one provider. Never throws for compile failures: a
    /// provider whose plugin library or dependencies are absent is a matrix entry.
    /// </summary>
    private static MatrixRow CompileTarget(
        string model,
        ProviderId target,
        string? output,
        string ortVersion,
        IReadOnlyDictionary<string, string> epOptions,
        string[] epLibraryArgs,
        bool allowPartial,
        bool matrix)
    {
        string? artifact = output;
        OnnxCompiler.CompileOutcome outcome;
        try
        {
            // Vendored resolution is provider-specific: it discovers the right plugin
            // variant (e.g. the WSL2-patched trt-rtx build) and preloads bundled
            // dependency libraries only for the requested provider, so it runs per
            // target, exactly like `linml run`.
            var mappings = ProviderArgs.ResolveEpLibraries(epLibraryArgs, target);
            IEnumerable<string> explicitArgs = epLibraryArgs;
            if (matrix)
            {
                mappings = mappings.Where(kv => ProviderArgs.IsMappingFor(kv.Key, target))
                    .ToDictionary(kv => kv.Key, kv => kv.Value, StringComparer.Ordinal);
                explicitArgs = epLibraryArgs.Where(arg =>
                {
                    int split = arg.IndexOf('=');
                    return split > 0 && ProviderArgs.IsMappingFor(arg[..split].Trim(), target);
                });
            }
            var epLibraries = ProviderArgs.RegisterEpLibraries(mappings, explicitArgs, requiredProvider: target);

            var snapshotDirectory = Directory.CreateTempSubdirectory("linml-compile-");
            string? modelDigestForSidecar = null;
            IReadOnlyDictionary<string, string>? scopedOptionsForSidecar = null;
            try
            {
                string snapshot = EpContextCache.CopyModelSnapshot(model, snapshotDirectory.FullName);
                string modelDigest = EpContextCache.ModelDigest(snapshot);
                var scopedOptions = ProviderArgs.OptionsForProvider(epOptions, target);
                modelDigestForSidecar = modelDigest;
                scopedOptionsForSidecar = scopedOptions;
                if (artifact is null)
                {
                    artifact = EpContextCache.CompiledModelPath(
                        EpContextCache.CacheRoot(), target.Value, ortVersion, modelDigest, scopedOptions,
                        EpContextCache.PluginBuildDigest(target.Value, epLibraries));
                }
                outcome = OnnxCompiler.CompileForProvider(
                    snapshot, target, artifact, scopedOptions, epLibraries,
                    errorIfNoNodesCompiled: !allowPartial);
            }
            finally
            {
                snapshotDirectory.Delete(recursive: true);
            }

            // Sidecar: only for cache-keyed artifacts (explicit --output stays untouched).
            // Best-effort — the artifact is already valid without it; a failure here
            // must not turn a successful compile into a failure.
            if (outcome.Success && output is null && artifact is not null)
            {
                try
                {
                    EpContextCacheScanner.WriteSidecar(artifact, new CacheSidecar
                    {
                        ModelPath = Path.GetFullPath(model),
                        ModelDigest = modelDigestForSidecar,
                        Provider = target.Value,
                        OrtVersion = ortVersion,
                        Options = scopedOptionsForSidecar is { Count: > 0 } opts ? new Dictionary<string, string>(opts) : null,
                        ArtifactBytes = outcome.ArtifactBytes,
                        CreatedUtc = DateTimeOffset.UtcNow,
                        LinmlVersion = typeof(CompileCommand).Assembly
                            .GetCustomAttribute<System.Reflection.AssemblyInformationalVersionAttribute>()
                            ?.InformationalVersion,
                    });
                }
                catch (Exception ex)
                {
                    Console.Error.WriteLine($"Warning: compiled artifact written, but the cache sidecar could not be written: {ex.Message}");
                }
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            outcome = new OnnxCompiler.CompileOutcome(false, ex.Message, TimeSpan.Zero, 0);
        }

        string detail = outcome.Success
            ? outcome.Unsupported
                ? $"no nodes compiled; passthrough artifact -> {artifact}"
                : $"compiled in {outcome.Duration.TotalMilliseconds:F0}ms, {outcome.ArtifactBytes} bytes -> {artifact}"
            : outcome.Unsupported
                ? "EP does not support AOT compilation"
                : outcome.ErrorMessage ?? "compile failed";
        return new MatrixRow(target.Value, outcome.Success, detail,
            (long)outcome.Duration.TotalMilliseconds, outcome.ArtifactBytes, outcome.Unsupported);
    }

    private static void WriteRows(List<MatrixRow> rows, bool json)
    {
        if (json)
        {
            Console.WriteLine(JsonSerializer.Serialize(rows.Select(r => new
            {
                provider = r.Provider,
                success = r.Success,
                unsupported = r.Unsupported,
                detail = r.Detail,
                durationMs = r.Ms,
                artifactBytes = r.Bytes
            })));
            return;
        }

        foreach (var r in rows)
        {
            string status = r.Unsupported ? "unsupported" : r.Success ? "compiled" : "failed";
            Console.WriteLine($"{r.Provider,-12} {status,-11} {r.Detail}");
        }
    }

    private static string CacheRoot() =>
        Path.Combine(
            Environment.GetEnvironmentVariable("XDG_CACHE_HOME") is { Length: > 0 } xdg
                ? xdg
                : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cache"),
            "linml");
}
