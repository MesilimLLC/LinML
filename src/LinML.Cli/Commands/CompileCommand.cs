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

    private sealed record MatrixRow(string Provider, bool Success, string Detail, long Ms, long Bytes, bool Unsupported, bool Verified);

    public static Command Create(Microsoft.Extensions.DependencyInjection.ServiceProvider _, Option<bool> jsonOption)
    {
        var command = new Command("compile", "Compile a model ahead-of-time for an execution provider");

        var modelOption = new Option<string>("--model") { Description = "Path to the ONNX model file", Required = true };
        var providerOption = new Option<string?>("--provider") { Description = "Target provider (cpu, cuda, trt, trt-rtx, openvino, qnn, migraphx). Omit for the full matrix." };
        var outputOption = new Option<string?>("--output") { Description = "Compiled artifact path (default: cache-keyed location)" };
        var epOptionOption = new Option<string[]>("--ep-option") { Description = "Provider option: key=value or provider:key=value (repeatable)" };
        var epLibraryOption = new Option<string[]>("--ep-library") { Description = "Plugin EP library as name=path (repeatable)" };
        var allowPartialOption = new Option<bool>("--allow-partial") { Description = "Allow a partially compiled artifact: subgraphs the provider cannot compile stay on CPU fallback inside the artifact. If nothing compiles, no artifact is written and the provider reports unsupported" };

        var verifyOption = new Option<bool>("--verify") { Description = "After compiling, load the artifact into a session for the same provider and publish it only if it loads (slower: TensorRT builds an engine). Without it the artifact is only checked for compiled nodes" };

        command.Options.Add(modelOption);
        command.Options.Add(providerOption);
        command.Options.Add(outputOption);
        command.Options.Add(epOptionOption);
        command.Options.Add(epLibraryOption);
        command.Options.Add(allowPartialOption);
        command.Options.Add(verifyOption);

        command.SetAction(parseResult => Execute(
            parseResult.GetValue(modelOption)!,
            parseResult.GetValue(providerOption),
            parseResult.GetValue(outputOption),
            parseResult.GetValue(epOptionOption) ?? [],
            parseResult.GetValue(epLibraryOption) ?? [],
            parseResult.GetValue(allowPartialOption),
            parseResult.GetValue(verifyOption),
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
        bool verify,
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
                rows.Add(CompileTarget(model, target, output, ortVersion, epOptions, epLibraryArgs, allowPartial, verify, matrix: providerName is null));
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
        bool verify,
        bool matrix)
    {
        string? artifact = output;
        OnnxCompiler.CompileOutcome outcome;
        try
        {
            var epLibraries = RegisterTargetLibraries(target, epLibraryArgs, matrix);

            var snapshotDirectory = Directory.CreateTempSubdirectory("linml-compile-");
            string modelDigest;
            IReadOnlyDictionary<string, string> scopedOptions;
            try
            {
                string snapshot = EpContextCache.CopyModelSnapshot(model, snapshotDirectory.FullName);
                modelDigest = EpContextCache.ModelDigest(snapshot);
                scopedOptions = ProviderArgs.OptionsForProvider(epOptions, target);
                artifact ??= EpContextCache.CompiledModelPath(
                    EpContextCache.CacheRoot(), target.Value, ortVersion, modelDigest, scopedOptions,
                    EpContextCache.PluginBuildDigest(target.Value, epLibraries));
                outcome = OnnxCompiler.CompileForProvider(
                    snapshot, target, artifact, scopedOptions, epLibraries,
                    errorIfNoNodesCompiled: !allowPartial, verifyLoad: verify);
            }
            finally
            {
                snapshotDirectory.Delete(recursive: true);
            }

            // --allow-partial found nothing to compile for this key: an artifact an earlier
            // version left here is stale. Only the mode that used to write it cleans it up.
            if (outcome.NothingCompiled && output is null)
            {
                RemoveStalePassthroughArtifact(artifact!);
            }

            // Sidecar: only for cache-keyed artifacts (explicit --output stays untouched).
            if (outcome.Success && output is null)
            {
                TryWriteSidecar(artifact, new CacheSidecar
                {
                    ModelPath = Path.GetFullPath(model),
                    ModelDigest = modelDigest,
                    Provider = target.Value,
                    OrtVersion = ortVersion,
                    Options = scopedOptions.Count > 0 ? new Dictionary<string, string>(scopedOptions) : null,
                    ArtifactBytes = outcome.ArtifactBytes,
                    CreatedUtc = DateTimeOffset.UtcNow,
                    LinmlVersion = typeof(CompileCommand).Assembly
                        .GetCustomAttribute<System.Reflection.AssemblyInformationalVersionAttribute>()
                        ?.InformationalVersion,
                });
            }
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            outcome = new OnnxCompiler.CompileOutcome(false, ex.Message, TimeSpan.Zero, 0);
        }

        return new MatrixRow(target.Value, outcome.Success, DescribeOutcome(outcome, artifact),
            (long)outcome.Duration.TotalMilliseconds, outcome.ArtifactBytes, outcome.Unsupported, outcome.Verified);
    }

    /// <summary>
    /// Resolves and registers the plugin libraries for one target. Vendored resolution is
    /// provider-specific: it discovers the right plugin variant (e.g. the WSL2-patched
    /// trt-rtx build) and preloads bundled dependency libraries only for the requested
    /// provider, so it runs per target, exactly like `linml run`.
    /// </summary>
    private static IReadOnlyDictionary<string, string> RegisterTargetLibraries(
        ProviderId target,
        string[] epLibraryArgs,
        bool matrix)
    {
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
        return ProviderArgs.RegisterEpLibraries(mappings, explicitArgs, requiredProvider: target);
    }

    // Best-effort: the artifact is already valid without the sidecar, so a failure here
    // must not turn a successful compile into a failure.
    private static void TryWriteSidecar(string artifact, CacheSidecar sidecar)
    {
        try
        {
            EpContextCacheScanner.WriteSidecar(artifact, sidecar);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Warning: compiled artifact written, but the cache sidecar could not be written: {ex.Message}");
        }
    }

    // Versions before the one that stopped publishing them cached a "passthrough" artifact
    // (no EPContext node) at this key for --allow-partial. It is the first file a later
    // session looks for, so a cache-keyed --allow-partial compile that finds nothing to
    // compile removes it. `artifact` is always the content-addressed cache path here
    // (--output is null), never a user-supplied file such as the source model.
    // Only that exact kind of file goes: a real artifact, or a file that cannot be read,
    // is left in place. Best-effort, like the sidecar.
    private static void RemoveStalePassthroughArtifact(string artifact)
    {
        try
        {
            if (!File.Exists(artifact) || !OnnxCompiler.IsPassthroughArtifact(artifact))
            {
                return;
            }

            File.Delete(artifact);
            File.Delete(EpContextCacheScanner.SidecarPathFor(artifact));
            Console.Error.WriteLine($"Note: removed a stale artifact left by an earlier version (it contained no compiled nodes): {artifact}");
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"Warning: could not remove the stale artifact {artifact}: {ex.Message}");
        }
    }

    private static string DescribeOutcome(OnnxCompiler.CompileOutcome outcome, string? artifact)
    {
        if (outcome.NothingCompiled)
        {
            return OnnxCompiler.NoArtifactMessage;
        }

        if (!outcome.Success)
        {
            return outcome.Unsupported
                ? "EP does not support AOT compilation"
                : outcome.ErrorMessage ?? "compile failed";
        }

        string verified = outcome.Verified ? ", verified loadable" : "";
        return $"compiled in {outcome.Duration.TotalMilliseconds:F0}ms, {outcome.ArtifactBytes} bytes{verified} -> {artifact}";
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
                artifactBytes = r.Bytes,
                verified = r.Verified
            })));
            return;
        }

        foreach (var r in rows)
        {
            string status = r.Unsupported ? "unsupported" : r.Success ? "compiled" : "failed";
            Console.WriteLine($"{r.Provider,-12} {status,-11} {r.Detail}");
        }
    }
}
