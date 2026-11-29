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
    public sealed record CompileOutcome(
        bool Success,
        string? ErrorMessage,
        TimeSpan Duration,
        long ArtifactBytes,
        bool Unsupported = false);

    /// <summary>
    /// Compiles <paramref name="modelPath"/> for <paramref name="provider"/> into a
    /// self-contained (embed-mode) compiled model at <paramref name="outputPath"/>.
    /// EP registration is identical to session creation because it flows through the
    /// same <see cref="EpAppender"/> path. Never throws for compile failures: the
    /// outcome carries the verdict, which is what makes this usable as a
    /// compatibility probe.
    /// </summary>
    public static CompileOutcome CompileForProvider(
        string modelPath,
        ProviderId provider,
        string outputPath,
        IReadOnlyDictionary<string, string>? options = null,
        IReadOnlyDictionary<string, string>? epLibraries = null,
        bool errorIfNoNodesCompiled = true)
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
            File.Move(tempPath, outputPath, overwrite: true);
            CudaStickyError.Clear();

            long bytes = File.Exists(outputPath) ? new FileInfo(outputPath).Length : 0;
            // With partial compile allowed, ORT does not throw when an EP compiles
            // zero nodes; it writes a passthrough artifact instead. Such an artifact
            // contains no EPContext ops, which makes the verdict detectable: the
            // provider still does not support AOT compilation for this model.
            bool unsupported = !errorIfNoNodesCompiled && !ContainsEpContextNodes(outputPath);
            return new CompileOutcome(true, null, System.Diagnostics.Stopwatch.GetElapsedTime(start), bytes, unsupported);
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

    internal static bool IsKnownNonCompilingProvider(ProviderId provider) =>
        provider.Value is "CPUExecutionProvider" or "CUDAExecutionProvider" or "TensorrtExecutionProvider";
    /// <summary>
    /// Streaming check for <c>EPContext</c> ops in a compiled artifact. Compiled
    /// subgraphs are stored as EPContext nodes whose domain string is embedded in
    /// the protobuf, so the marker cannot be absent from a real compiled model;
    /// a false positive would only come from an input literally named EPContext.
    /// </summary>
    private static bool ContainsEpContextNodes(string path)
    {
        ReadOnlySpan<byte> needle = "EPContext"u8;
        const int ChunkSize = 1 << 20;
        byte[] scratch = new byte[ChunkSize + needle.Length];
        int carry = 0;
        using var stream = File.OpenRead(path);
        int read;
        while ((read = stream.Read(scratch, carry, ChunkSize)) > 0)
        {
            ReadOnlySpan<byte> window = scratch.AsSpan(0, carry + read);
            if (window.IndexOf(needle) >= 0)
            {
                return true;
            }
            int keep = Math.Min(needle.Length - 1, window.Length);
            Buffer.BlockCopy(scratch, window.Length - keep, scratch, 0, keep);
            carry = keep;
        }
        return false;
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
