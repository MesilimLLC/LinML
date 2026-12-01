using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using LinML.Cli;
using LinML.Contracts;
using LinML.Runtime.Onnx;
using Microsoft.Extensions.DependencyInjection;

namespace LinML.Native;

/// <summary>
/// Exported C ABI. See bindings/native/linml.h for the contract. All entry
/// points never throw across the boundary: failures are reported via
/// <see cref="LastError"/> and a zero/NULL return.
///
/// Lifetimes: strings returned to the caller (<c>linml_session_run</c>) are
/// allocated with CoTaskMem and must be released with <see cref="StringFree"/>.
/// Session handles are GCHandle indices; <see cref="SessionFree"/> releases them.
/// Handles must not be used after free. <c>linml_last_error</c> returns a
/// pointer valid until the next call on the same thread.
/// </summary>
public static class NativeExports
{
    private sealed class SessionContext
    {
        public required ServiceProvider Services { get; init; }
        public required IInferenceSession Session { get; init; }
        public required ProviderId? RequestedProvider { get; init; }
        public required ProviderId SelectedProvider { get; init; }
        public required IReadOnlyList<FallbackStep> FallbackChain { get; init; }
        public required ModelIdentity Model { get; init; }
    }

    private static readonly IntPtr VersionPointer = StringToCoTaskPtr($"linml/{AppVersion}");
    private static string AppVersion =>
        typeof(NativeExports).Assembly
            .GetCustomAttribute<System.Reflection.AssemblyInformationalVersionAttribute>()
            ?.InformationalVersion ?? "unknown";

    // ----- thread-local error slot -----

    [ThreadStatic]
    private static GCHandle _lastError;

    private static void SetError(string? message)
    {
        if (_lastError.IsAllocated)
        {
            _lastError.Free();
        }
        if (message is null)
        {
            return;
        }
        _lastError = GCHandle.Alloc(Encoding.UTF8.GetBytes(message + "\0"), GCHandleType.Pinned);
    }

    private static IntPtr ErrorPointer() =>
        _lastError.IsAllocated ? _lastError.AddrOfPinnedObject() : IntPtr.Zero;

    private static IntPtr Fail(string message)
    {
        SetError(message);
        return IntPtr.Zero;
    }

    private static string? Utf8(IntPtr ptr) => ptr == IntPtr.Zero ? null : Marshal.PtrToStringUTF8(ptr);

    private static string? NullIfEmpty(string? s) => string.IsNullOrWhiteSpace(s) ? null : s;

    private static IntPtr StringToCoTaskPtr(string value) => Marshal.StringToCoTaskMemUTF8(value);

    private static GCHandle AllocHandle(object target) =>
        GCHandle.Alloc(target);

    private static SessionContext? GetContext(IntPtr handle)
    {
        if (handle == IntPtr.Zero)
        {
            return null;
        }
        try
        {
            return GCHandle.FromIntPtr(handle).Target as SessionContext;
        }
        catch (Exception)
        {
            return null;
        }
    }

    // ----- exports -----

    /// <summary>Version string, e.g. "0.7.0+abcdef". Points to static storage; do not free.</summary>
    [UnmanagedCallersOnly(EntryPoint = "linml_version")]
    public static IntPtr Version() => VersionPointer;

    /// <summary>Last error for the calling thread, or an empty string if none. Valid until the next linml_* call on this thread.</summary>
    [UnmanagedCallersOnly(EntryPoint = "linml_last_error")]
    public static IntPtr LastError()
    {
        if (!_lastError.IsAllocated)
        {
            SetError(string.Empty);
        }
        return ErrorPointer();
    }

    /// <summary>
    /// Create a session. <paramref name="provider"/> may be NULL/empty for auto selection;
    /// provider aliases match the CLI (cpu, cuda, trt, trt-rtx, openvino, migraphx, qnn) or a raw ORT EP name.
    /// <paramref name="epOptionsJson"/> is a JSON object of string-to-string options, e.g. {"trt:trt_engine_cache_enabled":"1"};
    /// provider scoping works exactly as in --ep-option. LINML_EP_LIBRARIES is honored.
    /// Returns NULL on failure; see linml_last_error().
    /// </summary>
    [UnmanagedCallersOnly(EntryPoint = "linml_session_create")]
    public static IntPtr SessionCreate(IntPtr modelPath, IntPtr provider, IntPtr epOptionsJson, int requireProvider)
    {
        SetError(null);
        if (!TryResolveModelPath(modelPath, out string? fullModel, out string? modelError))
        {
            return Fail(modelError!);
        }
        if (!TryParseProvider(Utf8(provider), out ProviderId? preferred, out string? providerError))
        {
            return Fail(providerError!);
        }
        bool required = requireProvider != 0;

        // Preload vendored dependencies (cuDNN, TensorRT, ...) before any plugin is registered.
        // Best-effort: same contract as the CLI's startup preload.
        try
        {
            LinML.Catalog.GpuDependencyLoader.PreloadVendored();
        }
        catch
        {
            // preload failures are reported by provider discovery/registration, not here
        }

        if (!TryResolveEpLibraries(preferred, required, Utf8(provider), out IReadOnlyDictionary<string, string>? epLibraries, out string? libraryError))
        {
            return Fail(libraryError!);
        }
        if (!TryParseEpOptions(epOptionsJson, out IReadOnlyDictionary<string, string>? epOptions, out string? optionsError))
        {
            return Fail(optionsError!);
        }

        return OpenSession(fullModel!, preferred, required, epOptions!, epLibraries!);
    }

    private static bool TryResolveModelPath(IntPtr modelPath, out string? fullModel, out string? error)
    {
        fullModel = null;
        error = null;
        string? model = Utf8(modelPath);
        if (string.IsNullOrWhiteSpace(model))
        {
            error = "model_path must be a non-empty, null-terminated UTF-8 path";
            return false;
        }
        if (!File.Exists(model))
        {
            error = $"model not found: {model}";
            return false;
        }
        try
        {
            fullModel = Path.GetFullPath(model);
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException or PathTooLongException)
        {
            error = $"invalid model_path: {ex.Message}";
            return false;
        }
        return true;
    }

    private static bool TryParseProvider(string? providerName, out ProviderId? preferred, out string? error)
    {
        preferred = null;
        error = null;
        try
        {
            preferred = ProviderArgs.ParseProvider(NullIfEmpty(providerName));
            return true;
        }
        catch (ArgumentException ex)
        {
            error = ex.Message;
            return false;
        }
    }

    private static bool TryResolveEpLibraries(
        ProviderId? preferred,
        bool requireProvider,
        string? providerName,
        out IReadOnlyDictionary<string, string>? epLibraries,
        out string? error)
    {
        // Parsing registers nothing: an inherited mapping registered ahead of resolution
        // would block a different path that resolution picks (e.g. TRT_RTX_CUSTOM_EP).
        if (!TryParseInheritedEpLibraries(out IReadOnlyDictionary<string, string> inherited, out error))
        {
            epLibraries = null;
            return false;
        }

        try
        {
            // Same resolution as `linml run`: all vendored plugins for auto selection.
            var resolved = preferred is null
                ? ProviderArgs.ResolveAllVendoredEpLibraries(Array.Empty<string>())
                : ProviderArgs.ResolveEpLibraries(Array.Empty<string>(), preferred);
            epLibraries = ProviderArgs.RegisterEpLibraries(
                resolved, Array.Empty<string>(), requiredProvider: preferred);
            return true;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            if (requireProvider)
            {
                epLibraries = null;
                error = $"Required provider '{providerName ?? "unknown"}' unavailable: {ex.Message}";
                return false;
            }
        }

        return TryRegisterInheritedEpLibraries(inherited, out epLibraries, out error);
    }

    private static bool TryParseInheritedEpLibraries(
        out IReadOnlyDictionary<string, string> inherited,
        out string? error)
    {
        error = null;
        try
        {
            inherited = ProviderArgs.ParseEpLibraries(Array.Empty<string>());
            return true;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            // Bad configuration must not escape the unmanaged entry point.
            inherited = new Dictionary<string, string>();
            error = $"invalid EP library configuration: {ex.Message}";
            return false;
        }
    }

    private static bool TryRegisterInheritedEpLibraries(
        IReadOnlyDictionary<string, string> inherited,
        out IReadOnlyDictionary<string, string>? epLibraries,
        out string? error)
    {
        error = null;
        try
        {
            epLibraries = ProviderArgs.RegisterEpLibraries(inherited, Array.Empty<string>());
            return true;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            epLibraries = null;
            error = $"failed to register EP libraries: {ex.Message}";
            return false;
        }
    }

    private static bool TryParseEpOptions(
        IntPtr epOptionsJson,
        out IReadOnlyDictionary<string, string>? epOptions,
        out string? error)
    {
        epOptions = new Dictionary<string, string>();
        error = null;
        string? optionsJson = Utf8(epOptionsJson);
        if (string.IsNullOrWhiteSpace(optionsJson))
        {
            return true;
        }
        try
        {
            epOptions = JsonSerializer.Deserialize(optionsJson, LinMLJsonContext.Default.DictionaryStringString)
                ?? new Dictionary<string, string>();
            return true;
        }
        catch (JsonException ex)
        {
            error = $"ep_options_json is not a flat JSON object of string values: {ex.Message}";
            return false;
        }
    }

    private static IntPtr OpenSession(
        string fullModel,
        ProviderId? preferred,
        bool required,
        IReadOnlyDictionary<string, string> epOptions,
        IReadOnlyDictionary<string, string> epLibraries)
    {
        ServiceProvider? services = null;
        try
        {
            services = ServiceRegistration.BuildServices();
            var identity = InputFiles.IdentifyModel(fullModel);
            var selection = InferencePipeline.Select(services, identity, preferred, required, epOptions);
            if (!selection.Decision.Success)
            {
                string message = InferencePipeline.FormatSelectionFailure(selection.Decision.FailureReason, preferred);
                services.Dispose();
                return Fail(message);
            }

            var opened = InferencePipeline.OpenSession(services, identity, selection, required, epOptions, epLibraries);
            if (!opened.Success || opened.Session is null)
            {
                string message = opened.ErrorMessage ?? "failed to create session";
                services.Dispose();
                return Fail(message);
            }

            var context = new SessionContext
            {
                Services = services,
                Session = opened.Session,
                RequestedProvider = preferred,
                SelectedProvider = opened.SelectedProvider,
                FallbackChain = opened.FallbackChain,
                Model = identity,
            };
            return GCHandle.ToIntPtr(AllocHandle(context));
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            services?.Dispose();
            return Fail(ex.Message);
        }
    }

    /// <summary>
    /// Return the provider actually selected for the session (e.g. "CPUExecutionProvider"),
    /// or NULL on error. Caller frees with linml_string_free.
    /// </summary>
    [UnmanagedCallersOnly(EntryPoint = "linml_session_provider")]
    public static IntPtr SessionProvider(IntPtr session)
    {
        SetError(null);
        if (GetContext(session) is not { } ctx)
        {
            return Fail("invalid session handle");
        }
        return StringToCoTaskPtr(ctx.SelectedProvider.Value);
    }

    /// <summary>
    /// Run inference. <paramref name="inputsJson"/> uses the `linml run --inputs` schema
    /// ({"tensors":[{"name","type","shape","data"}...]}). Returns a newly allocated
    /// JSON string (same shape as `linml run --json`) or NULL on error. Free with linml_string_free.
    /// </summary>
    [UnmanagedCallersOnly(EntryPoint = "linml_session_run")]
    public static IntPtr SessionRun(IntPtr session, IntPtr inputsJson)
    {
        SetError(null);
        if (GetContext(session) is not { } ctx)
        {
            return Fail("invalid session handle");
        }

        string? inputsText = Utf8(inputsJson);
        if (string.IsNullOrWhiteSpace(inputsText))
        {
            return Fail("inputs_json must be a non-empty, null-terminated UTF-8 string");
        }

        List<TensorInput> inputs;
        try
        {
            var doc = JsonSerializer.Deserialize(inputsText, LinMLJsonContext.Default.InputDocument)
                ?? throw new InvalidOperationException("inputs JSON parsed as null");
            inputs = InputFiles.ToTensorInputs(doc);
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException or FormatException)
        {
            return Fail($"invalid inputs JSON: {ex.Message}");
        }

        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        IReadOnlyList<TensorOutput> outputs;
        try
        {
            outputs = ctx.Session.Run(inputs);
        }
        catch (Exception ex)
        {
            return Fail($"inference failed: {ex.Message}");
        }
        stopwatch.Stop();

        var result = new InferenceResult
        {
            RequestedProvider = ctx.RequestedProvider,
            SelectedProvider = ctx.SelectedProvider,
            FallbackChain = ctx.FallbackChain,
            Outputs = outputs,
            Duration = stopwatch.Elapsed,
            Model = ctx.Model,
            RuntimeVersion = OnnxRuntimeDiagnostics.GetRuntimeVersion(),
            Diagnostics = [],
            NodePlacements = [],
        };

        try
        {
            string json = JsonSerializer.Serialize(result, LinMLJsonContext.Default.InferenceResult);
            return StringToCoTaskPtr(json);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            return Fail($"failed to serialize result: {ex.Message}");
        }
    }

    /// <summary>Release a session created by <see cref="SessionCreate"/>. Safe to call once; passing an unknown handle is a no-op.</summary>
    [UnmanagedCallersOnly(EntryPoint = "linml_session_free")]
    public static void SessionFree(IntPtr session)
    {
        if (session == IntPtr.Zero)
        {
            return;
        }
        try
        {
            var handle = GCHandle.FromIntPtr(session);
            if (handle.Target is SessionContext ctx)
            {
                try
                {
                    ctx.Session.Dispose();
                }
                finally
                {
                    ctx.Services.Dispose();
                }
            }
            handle.Free();
        }
        catch (Exception)
        {
            // freeing a bogus handle must not take down the host process
        }
    }

    /// <summary>Free a string returned by this library.</summary>
    [UnmanagedCallersOnly(EntryPoint = "linml_string_free")]
    public static void StringFree(IntPtr value)
    {
        if (value != IntPtr.Zero)
        {
            Marshal.FreeCoTaskMem(value);
        }
    }
}
