using LinML.Contracts;
using Microsoft.ML.OnnxRuntime;

namespace LinML.Runtime.Onnx;

/// <summary>
/// Explicit ahead-of-time compilation via the ORT 1.32 compile API
/// (<see cref="OrtModelCompilationOptions"/>). Where the implicit ep.context
/// cache accelerates repeat session creation as a side effect, explicit
/// compilation produces a self-contained compiled-model artifact up front:
/// session creation later skips the compile step entirely, and a compile
/// failure here is the strongest available provider-compatibility signal —
/// it happens before any inference is attempted.
/// </summary>
public static class OnnxCompiler
{
    /// <summary>
    /// <see cref="Success"/> means an artifact containing at least one EPContext node was
    /// published. <see cref="NothingCompiled"/> is a compile that was allowed to be partial
    /// finishing without error but producing no EPContext node: no artifact was written and
    /// the outcome is a failure flagged <see cref="Unsupported"/>. Strict mode reports the
    /// same situation as a thrown compile failure; for the built-in cpu, cuda and trt
    /// providers that carries the same <see cref="Unsupported"/> flag, but for a plugin EP
    /// it does not (zero nodes there may only mean the EP claimed none from this model),
    /// whereas this partial path has always flagged <see cref="Unsupported"/> and still does.
    /// <see cref="Verified"/> is true only when a load check was requested and the published
    /// artifact passed it.
    /// </summary>
    public sealed record CompileOutcome(
        bool Success,
        string? ErrorMessage,
        TimeSpan Duration,
        long ArtifactBytes,
        bool Unsupported = false,
        bool NothingCompiled = false,
        bool Verified = false);

    /// <summary>
    /// Compiles <paramref name="modelPath"/> for <paramref name="provider"/> into a
    /// self-contained (embed-mode) compiled model at <paramref name="outputPath"/>.
    /// EP registration is identical to session creation because it flows through the
    /// same <see cref="EpAppender"/> path. Never throws for compile failures: the
    /// outcome carries the verdict, which is what makes this usable as a
    /// compatibility probe. With <c>verifyLoad</c>, the compiled artifact is also loaded into
    /// a throwaway session for the same provider before it is published; one that fails to
    /// load is not published and the outcome is a failure carrying the load error. That costs
    /// a session creation (for TensorRT, an engine build), so it is off by default.
    /// </summary>
    public static CompileOutcome CompileForProvider(
        string modelPath,
        ProviderId provider,
        string outputPath,
        IReadOnlyDictionary<string, string>? options = null,
        IReadOnlyDictionary<string, string>? epLibraries = null,
        bool errorIfNoNodesCompiled = true,
        bool verifyLoad = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        ArgumentNullException.ThrowIfNull(provider);
        ArgumentException.ThrowIfNullOrEmpty(outputPath);

        var start = System.Diagnostics.Stopwatch.GetTimestamp();
        // Compile into a temp sibling and move it into place only on success: a failed
        // compile never leaves a partial artifact, and an existing file at outputPath
        // (for example the source model itself) is never touched until a complete
        // artifact exists to replace it.
        string tempPath = Path.ChangeExtension(outputPath, $"tmp-{Guid.NewGuid():N}.onnx");
        try
        {
            // GetFullPath first: for a bare filename GetDirectoryName returns "" (not a
            // usable directory), which Directory.CreateDirectory rejects.
            string? outputDir = Path.GetDirectoryName(Path.GetFullPath(outputPath));
            if (!string.IsNullOrEmpty(outputDir))
            {
                Directory.CreateDirectory(outputDir);
            }
            using var sessionOptions = new SessionOptions();
            EpAppender.Append(sessionOptions, provider, options, epLibraries);

            using var compileOptions = new OrtModelCompilationOptions(sessionOptions);
            compileOptions.SetInputModelPath(modelPath);
            compileOptions.SetOutputModelPath(tempPath);
            compileOptions.SetEpContextEmbedMode(true);
            if (errorIfNoNodesCompiled)
            {
                compileOptions.SetFlags(OrtCompileApiFlags.ERROR_IF_NO_NODES_COMPILED);
            }

            compileOptions.CompileModel();
            return FinishCompile(
                tempPath, outputPath, partialAllowed: !errorIfNoNodesCompiled,
                verifyLoad: verifyLoad
                    ? path => VerifyLoads(path, provider, options, epLibraries)
                    : null,
                start);
        }
        catch (Exception ex)
        {
            TryDelete(tempPath);
            CudaStickyError.Clear();
            // This text establishes only that no node was compiled. For the built-in
            // CPU, CUDA, and TensorRT providers that is a capability verdict; for
            // plugin EPs it may instead mean this model had no nodes they claimed.
            bool noNodesCompiled = ex.Message.Contains("Unable to compile any nodes", StringComparison.Ordinal);
            bool unsupported = noNodesCompiled && IsKnownNonCompilingProvider(provider);
            string errorMessage = noNodesCompiled && !unsupported
                ? "Unable to compile any nodes: the EP may lack compile support or may not have claimed any nodes from this model."
                : ex.Message;
            return new CompileOutcome(false, errorMessage, System.Diagnostics.Stopwatch.GetElapsedTime(start), 0, unsupported);
        }
    }

    /// <summary>
    /// Decides whether the freshly compiled <paramref name="tempPath"/> becomes the artifact
    /// at <paramref name="outputPath"/>, and moves it there if so.
    /// </summary>
    internal static CompileOutcome FinishCompile(
        string tempPath,
        string outputPath,
        bool partialAllowed,
        Action<string>? verifyLoad,
        long start)
    {
        // With partial compile allowed, ORT does not throw when an EP compiles zero
        // nodes; it still writes a file, and a file with no EPContext node is not a
        // compiled artifact. Do not publish it: the cache would hand it to every later
        // session, which may not even be able to load it (the built-in TensorRT EP
        // writes fused TRTKernel nodes that no runtime can resolve) and would silently
        // fall back to the original model each time. Report a failed, unsupported compile
        // (see CompileOutcome for how that differs from strict mode on plugin EPs).
        // Inspect node op_type fields so unrelated model text cannot change the verdict.
        if (partialAllowed)
        {
            bool compiledSomething;
            using (var compiledModel = File.OpenRead(tempPath))
            {
                compiledSomething = ContainsEpContextOperator(compiledModel);
            }

            if (!compiledSomething)
            {
                TryDelete(tempPath);
                CudaStickyError.Clear();
                return new CompileOutcome(
                    false, NoArtifactMessage, System.Diagnostics.Stopwatch.GetElapsedTime(start), 0,
                    Unsupported: true, NothingCompiled: true);
            }
        }

        // Opt-in: prove the artifact loads before it replaces anything. Having an EPContext
        // node is only a stand-in for "loads"; this is the real test, run on the temp file so
        // an artifact ORT rejects is never published and an existing outputPath is untouched.
        bool verified = false;
        if (verifyLoad is not null)
        {
            try
            {
                verifyLoad(tempPath);
                verified = true;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                TryDelete(tempPath);
                CudaStickyError.Clear();
                return new CompileOutcome(
                    false, $"compiled artifact failed to load and was not written: {ex.Message}",
                    System.Diagnostics.Stopwatch.GetElapsedTime(start), 0);
            }
        }

        File.Move(tempPath, outputPath, overwrite: true);
        CudaStickyError.Clear();

        long bytes = File.Exists(outputPath) ? new FileInfo(outputPath).Length : 0;
        return new CompileOutcome(true, null, System.Diagnostics.Stopwatch.GetElapsedTime(start), bytes, Verified: verified);
    }

    /// <summary>
    /// Loads <paramref name="artifactPath"/> into a throwaway session for
    /// <paramref name="provider"/>, set up exactly as session creation sets it up.
    /// Throws if ONNX Runtime cannot load it.
    /// </summary>
    internal static void VerifyLoads(
        string artifactPath,
        ProviderId provider,
        IReadOnlyDictionary<string, string>? options,
        IReadOnlyDictionary<string, string>? epLibraries)
    {
        using var sessionOptions = new SessionOptions();
        EpAppender.Append(sessionOptions, provider, options, epLibraries);
        using var session = new InferenceSession(artifactPath, sessionOptions);
    }

    /// <summary>Detail reported when a partial-allowed compile produced no EPContext node.</summary>
    public const string NoArtifactMessage = "no nodes compiled; no artifact written";

    internal static bool IsKnownNonCompilingProvider(ProviderId provider) =>
        provider.Value is "CPUExecutionProvider" or "CUDAExecutionProvider" or "TensorrtExecutionProvider";

    /// <summary>
    /// Checks parsed node operator types for <c>EPContext</c>, in the main graph and in
    /// control-flow subgraphs: ORT partitions those too, so a compiled partition can sit
    /// inside an <c>If</c>/<c>Loop</c> body.
    /// </summary>
    internal static bool ContainsEpContextOperator(Stream modelStream)
    {
        var model = OnnxProtobufReader.Parse(modelStream, includeSubgraphs: true);
        return model.Operators.Contains("EPContext", StringComparer.Ordinal);
    }

    /// <summary>
    /// True when <paramref name="path"/> is an ONNX model with no EPContext node: a cached
    /// "compiled" artifact that compiled nothing, as earlier versions published for
    /// <c>--allow-partial</c>. False when it holds one, and also when the file cannot be
    /// read or parsed, because nothing can then be concluded about it (ORT decides).
    /// </summary>
    public static bool IsPassthroughArtifact(string path)
    {
        try
        {
            using var stream = File.OpenRead(path);
            return !ContainsEpContextOperator(stream);
        }
        catch (Exception)
        {
            return false;
        }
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
