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
            return new CompileOutcome(true, null, System.Diagnostics.Stopwatch.GetElapsedTime(start), bytes);
        }
        catch (Exception ex)
        {
            TryDelete(tempPath);
            CudaStickyError.Clear();
            // ORT raises this exact text when no EP claimed any node for compilation,
            // which for an EP without a compile API (cpu, cuda, built-in trt) is a
            // permanent capability verdict rather than a transient failure. Tag it so
            // callers can distinguish "unsupported" from a real compile error.
            bool unsupported = ex.Message.Contains("Unable to compile any nodes", StringComparison.Ordinal);
            return new CompileOutcome(false, ex.Message, System.Diagnostics.Stopwatch.GetElapsedTime(start), 0, unsupported);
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
