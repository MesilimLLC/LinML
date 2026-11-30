using Microsoft.ML.OnnxRuntime;

namespace LinML.Runtime.Onnx;

/// <summary>
/// In-process ORT graph optimization: constant folding, fusion, dead-node
/// elimination and layout transforms. The optimized graph is written when a
/// session is constructed with <see cref="SessionOptions.OptimizedModelFilePath"/>,
/// so a successful call doubles as a load check on the rewritten model.
/// </summary>
public static class OnnxModelOptimizer
{
    /// <summary>
    /// Optimizes <paramref name="modelPath"/> at <paramref name="level"/> and writes
    /// the result to <paramref name="outputPath"/> (created directories included).
    /// </summary>
    public static void Optimize(
        string modelPath,
        string outputPath,
        GraphOptimizationLevel level = GraphOptimizationLevel.ORT_ENABLE_ALL)
    {
        ArgumentException.ThrowIfNullOrEmpty(modelPath);
        ArgumentException.ThrowIfNullOrEmpty(outputPath);
        // GetFullPath first: for a bare filename GetDirectoryName returns "" (not a
        // usable directory), which Directory.CreateDirectory rejects.
        string? outputDir = Path.GetDirectoryName(Path.GetFullPath(outputPath));
        if (!string.IsNullOrEmpty(outputDir))
        {
            Directory.CreateDirectory(outputDir);
        }

        using var sessionOptions = new SessionOptions
        {
            GraphOptimizationLevel = level,
            OptimizedModelFilePath = outputPath,
        };
        using var session = new InferenceSession(modelPath, sessionOptions);
    }
}
