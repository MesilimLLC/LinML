using LinML.Catalog;
using LinML.Contracts;
using LinML.Runtime.Onnx;

namespace LinML.Cli;

/// <summary>
/// Shared CLI parsing for provider selection and EP configuration.
/// </summary>
public static class ProviderArgs
{
    /// <summary>Environment variable with ';'-separated name=path plugin EP libraries.</summary>
    public const string EpLibrariesEnvVar = "LINML_EP_LIBRARIES";

    /// <summary>
    /// Environment variable pointing at a locally built TRT-RTX plugin .so.
    /// Overrides the vendored wheel for the trt-rtx provider; used for the
    /// WSL2 fallback build (scripts/build-trt-rtx-ep.sh). See docs/compatibility.md.
    /// </summary>
    public const string TrtRtxCustomEpEnvVar = "TRT_RTX_CUSTOM_EP";

    /// <summary>Known providers and their accepted --provider aliases.</summary>
    private static readonly (string[] Aliases, ProviderId Id)[] KnownProviders =
    [
        (["cpu", "cpuexecutionprovider"], ProviderId.Cpu),
        (["cuda", "cudaexecutionprovider"], ProviderId.Cuda),
        (["trt", "tensorrt", "tensorrtexecutionprovider"], ProviderId.Tensorrt),
        (["trt-rtx", "tensorrt-rtx", "nvtensort-rtx", "nv-tensorrt-rtx", "nvtensorrtrtxexecutionprovider", "tensorrtrtxexecutionprovider"], ProviderId.TensorrtRtx),
        (["openvino", "ov", "openvinoexecutionprovider"], ProviderId.OpenVino),
        (["qnn", "qnnexecutionprovider"], ProviderId.Qnn),
        (["migraphx", "amd", "migraphxexecutionprovider"], ProviderId.MigraphX),
    ];

    /// <summary>
    /// Parse a --provider value: short alias (cpu, cuda, trt, trt-rtx, openvino,
    /// qnn, migraphx) or a raw ORT EP name (e.g. CUDAExecutionProvider).
    /// Returns null when no provider was requested.
    /// </summary>
    public static ProviderId? ParseProvider(string? name)
    {
        if (string.IsNullOrWhiteSpace(name))
        {
            return null;
        }

        var lowered = name.Trim().ToLowerInvariant();
        foreach (var (aliases, id) in KnownProviders)
        {
            if (aliases.Contains(lowered))
            {
                return id;
            }
        }

        if (name.Contains("ExecutionProvider", StringComparison.Ordinal))
        {
            return new ProviderId(name.Trim());
        }

        throw new ArgumentException(
            $"Unknown provider '{name}'. Aliases: cpu, cuda, trt, trt-rtx, openvino, qnn, migraphx " +
            "(or a raw ORT EP name like CUDAExecutionProvider).");
    }

    // Handles of bundled runtime libraries loaded ahead of a plugin, kept for the life of the
    // process. A set, so resolving the same plugin again does not record a handle twice.
    private static readonly HashSet<IntPtr> BundledLibraryHandles = [];

    private static void KeepBundledLibraryHandles(IEnumerable<IntPtr> handles)
    {
        lock (BundledLibraryHandles)
        {
            BundledLibraryHandles.UnionWith(handles);
        }
    }

    /// <summary>
    /// Gets the canonical short alias for a known provider ID.
    /// </summary>
    public static string GetShortName(ProviderId id)
    {
        if (id == ProviderId.Cpu) return "cpu";
        if (id == ProviderId.Cuda) return "cuda";
        if (id == ProviderId.Tensorrt) return "tensorrt";
        if (id == ProviderId.TensorrtRtx) return "trt-rtx";
        if (id == ProviderId.OpenVino) return "openvino";
        if (id == ProviderId.MigraphX) return "migraphx";
        if (id == ProviderId.Qnn) return "qnn";
        return id.Value;
    }

    /// <summary>
    /// Parse repeated --ep-library name=path arguments plus the
    /// LINML_EP_LIBRARIES environment variable (';'-separated name=path).
    /// </summary>
    public static IReadOnlyDictionary<string, string> ParseEpLibraries(IEnumerable<string> args) =>
        ResolveEpLibraries(args, requestedProvider: null);

    /// <summary>
    /// Parse repeated --ep-library name=path arguments and LINML_EP_LIBRARIES,
    /// and automatically resolve and register vendored libraries from the catalog
    /// cache (~/.cache/linml/ep-plugins, ~/.local/linml-deps, etc.) if --ep-library
    /// was omitted for the requested provider.
    /// </summary>
    /// <param name="args">Repeated --ep-library name=path arguments.</param>
    /// <param name="requestedProvider">The provider whose plugin library is resolved, if any.</param>
    /// <param name="customRoot">Catalog install root to search before the defaults.</param>
    /// <param name="skipMalformed">Ignore entries not of the form name=path instead of throwing.</param>
    public static IReadOnlyDictionary<string, string> ResolveEpLibraries(
        IEnumerable<string> args,
        ProviderId? requestedProvider = null,
        string? customRoot = null,
        bool skipMalformed = false)
    {
        var (result, explicitArgKeys) = ReadMappings(args, skipMalformed);

        if (requestedProvider is not null)
        {
            var spec = KnownPlugins.All.FirstOrDefault(p => p.Id == requestedProvider);
            if (spec is not null)
            {
                ResolveSpecLibraryInto(result, explicitArgKeys, spec, customRoot);
            }
        }

        return result;
    }

    /// <summary>
    /// Parse repeated --ep-library name=path arguments and LINML_EP_LIBRARIES, and resolve
    /// every vendored catalog plugin applicable to this host, not just one requested provider.
    /// This is the zero-config (no --provider) resolution: automatic device selection can only
    /// rank the plugin EPs it can see, so they must all be registered before discovery.
    /// Specs the host cannot run (wrong architecture, missing hardware class) are skipped
    /// rather than registered-and-rejected, so their failure noise stays out of every run.
    /// </summary>
    public static IReadOnlyDictionary<string, string> ResolveAllVendoredEpLibraries(
        IEnumerable<string> args,
        string? customRoot = null,
        bool skipMalformed = false)
    {
        var (result, explicitArgKeys) = ReadMappings(args, skipMalformed);

        foreach (var spec in KnownPlugins.All)
        {
            if (NotApplicableNote(spec.Id) is not null)
            {
                continue;
            }

            ResolveSpecLibraryInto(result, explicitArgKeys, spec, customRoot);
        }

        return result;
    }

    /// <summary>
    /// The libraries an inference session needs. Zero-config (no preferred provider)
    /// resolves every vendored plugin applicable to this host, so automatic device
    /// selection ranks the full EP set rather than only the in-box providers; an explicit
    /// provider resolves just that one. Registers nothing.
    /// </summary>
    public static IReadOnlyDictionary<string, string> ResolveSessionEpLibraries(
        IEnumerable<string> args,
        ProviderId? preferred,
        string? customRoot = null) =>
        preferred is null
            ? ResolveAllVendoredEpLibraries(args, customRoot)
            : ResolveEpLibraries(args, preferred, customRoot);

    /// <summary>
    /// <see cref="ResolveSessionEpLibraries"/> followed by <see cref="RegisterEpLibraries"/>:
    /// the resolution shared by `linml run`, `linml serve` and the native library. Callers
    /// handle failures, including any fallback to the inherited mappings.
    /// </summary>
    /// <returns>The libraries that registered.</returns>
    public static IReadOnlyDictionary<string, string> ResolveAndRegisterSessionEpLibraries(
        IReadOnlyCollection<string> args,
        ProviderId? preferred,
        TextWriter? warnings = null,
        string? customRoot = null) =>
        RegisterEpLibraries(
            ResolveSessionEpLibraries(args, preferred, customRoot),
            args, requiredProvider: preferred, warnings: warnings);

    /// <summary>
    /// The mappings from LINML_EP_LIBRARIES overlaid with the --ep-library arguments,
    /// together with the keys named on the command line.
    /// </summary>
    private static (Dictionary<string, string> Mappings, HashSet<string> ExplicitArgKeys) ReadMappings(
        IEnumerable<string> args,
        bool skipMalformed)
    {
        var result = new Dictionary<string, string>(StringComparer.Ordinal);

        var env = Environment.GetEnvironmentVariable(EpLibrariesEnvVar);
        if (!string.IsNullOrWhiteSpace(env))
        {
            foreach (var pair in env.Split(';', StringSplitOptions.RemoveEmptyEntries))
            {
                AddPair(result, pair, "environment variable " + EpLibrariesEnvVar, skipMalformed);
            }
        }

        // Keys named explicitly on the command line. These outrank both the
        // inherited environment mapping and TRT_RTX_CUSTOM_EP.
        var explicitArgKeys = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var arg in args)
        {
            AddPair(result, arg, "--ep-library", skipMalformed);
            var eq = arg.IndexOf('=');
            if (eq > 0)
            {
                explicitArgKeys.Add(arg[..eq].Trim());
            }
        }

        return (result, explicitArgKeys);
    }

    /// <summary>
    /// Register only the libraries named by --ep-library, failing fast on a bad one. Runs
    /// ahead of vendored resolution; inherited mappings are left out because resolution may
    /// replace them, and a name cannot be re-registered with a different path.
    /// </summary>
    public static void RegisterCommandLineEpLibraries(IReadOnlyCollection<string> args)
    {
        var (mappings, explicitArgKeys) = ReadMappings(args, skipMalformed: false);
        RegisterEpLibraries(
            mappings.Where(kv => explicitArgKeys.Contains(kv.Key))
                .ToDictionary(kv => kv.Key, kv => kv.Value, StringComparer.Ordinal),
            args);
    }

    /// <summary>
    /// Resolve the library for one catalog plugin into <paramref name="result"/>, applying the
    /// override chain (explicit --ep-library, TRT_RTX_CUSTOM_EP, the WSL2 patched build, the
    /// stock wheel) and canonicalizing the key to the registration name. Bundled runtime
    /// libraries beside the plugin are preloaded so the plugin's dependencies resolve.
    /// </summary>
    private static void ResolveSpecLibraryInto(
        Dictionary<string, string> result,
        HashSet<string> explicitArgKeys,
        PluginPackageSpec spec,
        string? customRoot)
    {
        bool explicitOnCommandLine = explicitArgKeys.Any(key => IsMappingFor(key, spec));
        string? libraryPath = SelectLibraryPath(result, explicitOnCommandLine, spec, customRoot);
        if (libraryPath is null)
        {
            return;
        }

        // Drop any inherited/aliased mapping for this provider so it is
        // registered once, under the canonical name.
        foreach (var key in result.Keys.Where(key => IsMappingFor(key, spec)).ToList())
        {
            result.Remove(key);
        }

        var pluginDir = Path.GetDirectoryName(libraryPath);
        if (!string.IsNullOrEmpty(pluginDir))
        {
            KeepBundledLibraryHandles(
                PluginInstaller.LoadBundledLibraries(pluginDir, spec.LibraryFileName));
        }

        result[spec.RegistrationName] = libraryPath;
    }

    /// <summary>
    /// The library that overrides or fills the mapping for <paramref name="spec"/>, or null
    /// when the existing mappings stand (or nothing is installed).
    /// </summary>
    private static string? SelectLibraryPath(
        Dictionary<string, string> mappings,
        bool explicitOnCommandLine,
        PluginPackageSpec spec,
        string? customRoot)
    {
        bool alreadySpecified = mappings.Keys.Any(key => IsMappingFor(key, spec));
        string? overridePath = spec.Id == ProviderId.TensorrtRtx && !explicitOnCommandLine
            ? TrtRtxOverride(mappings, alreadySpecified, spec, customRoot)
            : null;

        return overridePath ?? (alreadySpecified ? null : spec.FindLibrary(customRoot));
    }

    private static string? TrtRtxOverride(
        Dictionary<string, string> mappings,
        bool alreadySpecified,
        PluginPackageSpec spec,
        string? customRoot)
    {
        // TRT_RTX_CUSTOM_EP points at a locally built plugin .so. It is the
        // documented override for trt-rtx, so it outranks a mapping inherited
        // from the environment (env-gpu-deps.sh); an explicit --ep-library
        // still wins over it.
        var custom = Environment.GetEnvironmentVariable(TrtRtxCustomEpEnvVar);
        if (!string.IsNullOrWhiteSpace(custom) && File.Exists(custom))
        {
            return custom;
        }

        // The opted-in WSL2 build outranks the stock wheel on WSL2 hosts: both when
        // nothing is mapped and when the inherited mapping (a shell that sourced
        // env-gpu-deps.sh before the patch was installed) is just the stock wheel.
        // An explicit --ep-library, TRT_RTX_CUSTOM_EP, or any other inherited path
        // stays authoritative.
        bool replaceable = !alreadySpecified
            || mappings.Any(kv => IsMappingFor(kv.Key, spec) && IsStockWheelPath(kv.Value, spec));
        return replaceable ? ResolveWslVariant(spec, customRoot) : null;
    }

    private static bool IsStockWheelPath(string path, PluginPackageSpec spec) =>
        string.Equals(Path.GetFileName(path), spec.LibraryFileName, StringComparison.Ordinal)
        && string.Equals(
            Path.GetFileName(Path.GetDirectoryName(path)),
            Path.GetFileName(spec.InstallSubdirectory),
            StringComparison.Ordinal);

    /// <summary>
    /// The vendored WSL2 build of <paramref name="spec"/> when this host is WSL2, it is
    /// installed, and the stock wheel's runtime libraries it links against are present
    /// (they are loaded here, ahead of the plugin); otherwise null.
    /// </summary>
    private static string? ResolveWslVariant(PluginPackageSpec spec, string? customRoot)
    {
        string? variant = KnownPlugins.WslVariantLibrary(spec, customRoot);
        if (variant is null || KnownPlugins.WslVariantRuntimeDirectory(customRoot) is not { } runtimeDir)
        {
            return null;
        }

        KeepBundledLibraryHandles(PluginInstaller.LoadBundledLibraries(runtimeDir, spec.LibraryFileName));
        return variant;
    }

    /// <summary>Parse repeated --ep-option key=value arguments into a dictionary.</summary>
    public static IReadOnlyDictionary<string, string> ParseEpOptions(IEnumerable<string> args)
    {
        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var arg in args)
        {
            var idx = arg.IndexOf('=');
            if (idx <= 0)
            {
                throw new ArgumentException(
                    $"Invalid --ep-option '{arg}'. Expected key=value or provider:key=value.");
            }
            result[arg[..idx]] = arg[(idx + 1)..];
        }
        return result;
    }

    /// <summary>
    /// Select the EP options that apply to a specific provider.
    /// Unprefixed keys (key=value) are global — they apply to every provider.
    /// Prefixed keys (provider:key=value, where provider is an alias or the raw
    /// EP name, case-insensitive) apply only to that provider. This keeps
    /// provider-specific options from leaking into fallback attempts of other
    /// providers (e.g. a trt_* option must not reach the CUDA append).
    /// </summary>
    public static IReadOnlyDictionary<string, string> OptionsForProvider(
        IReadOnlyDictionary<string, string> options,
        ProviderId provider)
    {
        var aliases = KnownProviders
            .FirstOrDefault(p => p.Id == provider).Aliases
            ?? [];
        var epNameLower = provider.Value.ToLowerInvariant();

        var result = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (key, value) in options)
        {
            var colon = key.IndexOf(':');
            if (colon < 0)
            {
                result[key] = value; // global
                continue;
            }

            var prefix = key[..colon].ToLowerInvariant();
            if (aliases.Contains(prefix) || prefix == epNameLower)
            {
                result[key[(colon + 1)..]] = value;
            }
        }
        return result;
    }

    /// <summary>
    /// Register plugin EP libraries with the ORT environment.
    /// Fails fast with a clear error when a library path is wrong.
    /// </summary>
    public static void EnsureEpLibrariesRegistered(IReadOnlyDictionary<string, string> epLibraries)
    {
        try
        {
            PluginEpRegistry.EnsureRegistered(epLibraries);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            throw new ArgumentException(
                $"Failed to register EP plugin library: {ex.Message}", ex);
        }
    }

    /// <summary>
    /// Register plugin EP libraries one at a time, isolating failures. A library named on
    /// the command line (<paramref name="epLibraryArgs"/>) or mapped for
    /// <paramref name="requiredProvider"/> still fails fast, as
    /// <see cref="EnsureEpLibrariesRegistered"/> does; any other library that fails to
    /// register (typically one inherited from LINML_EP_LIBRARIES whose runtime is missing
    /// on this host) is reported to <paramref name="warnings"/> and left out of the result,
    /// so it cannot break commands that do not use it.
    /// </summary>
    /// <returns>The libraries that registered.</returns>
    public static IReadOnlyDictionary<string, string> RegisterEpLibraries(
        IReadOnlyDictionary<string, string> epLibraries,
        IEnumerable<string> epLibraryArgs,
        ProviderId? requiredProvider = null,
        TextWriter? warnings = null)
    {
        var explicitKeys = CommandLineKeys(epLibraryArgs);
        var registered = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var (name, path) in epLibraries)
        {
            bool required = explicitKeys.Contains(name)
                || (requiredProvider is not null && IsRequiredMapping(name, requiredProvider));
            if (required)
            {
                EnsureEpLibrariesRegistered(new Dictionary<string, string> { [name] = path });
                registered[name] = path;
            }
            else if (TryRegisterEpLibrary(name, path, warnings))
            {
                registered[name] = path;
            }
        }
        return registered;
    }

    private static HashSet<string> CommandLineKeys(IEnumerable<string> epLibraryArgs)
    {
        var keys = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var arg in epLibraryArgs)
        {
            var eq = arg.IndexOf('=');
            if (eq > 0)
            {
                keys.Add(arg[..eq].Trim());
            }
        }
        return keys;
    }

    private static bool IsRequiredMapping(string name, ProviderId requiredProvider) =>
        KnownPlugins.All.Any(spec => spec.Id == requiredProvider && IsMappingFor(name, spec))
        || string.Equals(name, requiredProvider.Value, StringComparison.OrdinalIgnoreCase);

    private static bool TryRegisterEpLibrary(string name, string path, TextWriter? warnings)
    {
        try
        {
            PluginEpRegistry.EnsureRegistered(new Dictionary<string, string> { [name] = path });
            return true;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            warnings?.WriteLine($"Warning: skipping EP plugin library '{name}' ({path}): {ex.Message}");
            return false;
        }
    }

    /// <summary>
    /// Why <paramref name="provider"/> cannot run here and what to do about it, as a sentence
    /// to append to an error: the host lacks its hardware or architecture (no install hint, as
    /// installing it would not help), or its plugin library is not installed. Null otherwise.
    /// </summary>
    public static string? ProviderUnavailableHint(ProviderId? provider, string? root = null)
    {
        var spec = LinML.Catalog.KnownPlugins.All.FirstOrDefault(p => p.Id == provider);
        if (spec is null)
        {
            return null;
        }

        if (NotApplicableNote(spec.Id) is { } gap)
        {
            return $"{GetShortName(spec.Id)} is not applicable on this host: {gap}.";
        }

        return spec.FindLibrary(root) is null
            ? $"Run 'linml catalog install {GetShortName(spec.Id)}' to vendor missing libraries."
            : null;
    }

    /// <summary>
    /// Why this host lacks the hardware or architecture to run catalog plugin
    /// <paramref name="provider"/> (so installing it would not help), or null when it could run here
    /// or is not a catalog plugin.
    /// </summary>
    public static string? NotApplicableNote(ProviderId? provider)
    {
        var spec = LinML.Catalog.KnownPlugins.All.FirstOrDefault(p => p.Id == provider);
        return spec is null
            ? null
            : HostNotes.ArchitectureNote(
                    spec, System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant())
                ?? HostNotes.MigraphXHardwareNote(spec.Id, HostNotes.ProbeAmdRocm());
    }

    /// <summary>
    /// Registers, in this process, every catalog plugin that resolves on this host, so that
    /// discovery, readiness and catalog status all see the same EP devices. A plugin that
    /// does not resolve or fails to register is left for the caller's own checks to report.
    /// </summary>
    public static void RegisterCatalogPlugins(IEnumerable<string> epLibraryArgs, string? root)
    {
        var args = epLibraryArgs.ToList();
        foreach (var spec in LinML.Catalog.KnownPlugins.All)
        {
            IReadOnlyDictionary<string, string> resolved;
            try
            {
                resolved = ResolveEpLibraries(args, spec.Id, root, skipMalformed: true);
            }
            catch
            {
                continue; // this plugin's own mapping cannot be resolved; its readiness report says so
            }

            // Only this plugin's own mapping. An unrelated bad mapping (a missing file for another
            // plugin) must not stop this one from registering.
            foreach (var (name, path) in resolved.Where(kv => IsMappingFor(kv.Key, spec)))
            {
                try
                {
                    EnsureEpLibrariesRegistered(new Dictionary<string, string> { [name] = path });
                }
                catch
                {
                    // The failure is recorded by PluginLibraryRegistry, so readiness reports can say why.
                }
            }
        }
    }

    internal static bool IsMappingFor(string key, ProviderId provider)
    {
        var spec = KnownPlugins.All.FirstOrDefault(p => p.Id == provider);
        return spec is not null
            ? IsMappingFor(key, spec)
            : string.Equals(key, provider.Value, StringComparison.OrdinalIgnoreCase)
                || string.Equals(key, GetShortName(provider), StringComparison.OrdinalIgnoreCase);
    }

    private static bool IsMappingFor(string key, LinML.Catalog.PluginPackageSpec spec)
    {
        string shortName = GetShortName(spec.Id);
        return string.Equals(key, spec.RegistrationName, StringComparison.OrdinalIgnoreCase)
            || string.Equals(key, spec.Id.Value, StringComparison.OrdinalIgnoreCase)
            || string.Equals(key, shortName, StringComparison.OrdinalIgnoreCase);
    }

    private static void AddPair(
        Dictionary<string, string> result, string pair, string source, bool skipMalformed = false)
    {
        var idx = pair.IndexOf('=');
        if (idx <= 0)
        {
            if (skipMalformed)
            {
                return;
            }

            throw new ArgumentException(
                $"Invalid EP library '{pair}' from {source}. Expected name=path.");
        }
        result[pair[..idx].Trim()] = pair[(idx + 1)..].Trim();
    }
}
