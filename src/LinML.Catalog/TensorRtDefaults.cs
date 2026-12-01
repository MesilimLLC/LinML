namespace LinML.Catalog;

/// <summary>
/// LinML's defaults for the built-in TensorRT EP (<c>TensorrtExecutionProvider</c>).
/// </summary>
/// <remarks>
/// ONNX Runtime's TensorRT EP partitions a graph by parsing it, splitting around every node the
/// TensorRT parser rejects, and re-parsing the pieces, up to <c>trt_max_partition_iterations</c>
/// times (ORT default 1000). On graphs the parser keeps rejecting, such as a dynamic-int8
/// transformer full of <c>MatMulInteger</c>, each iteration is CPU-bound and allocates, so 1000
/// iterations look like a hang: one core at 100%, GPU idle, memory growing by ~75 MB/s until the
/// process is killed. Bounding the search makes the EP give up in seconds with ORT's own error
/// (or fall back), which LinML's normal provider-failure handling then reports or routes around.
/// Healthy models partition in a handful of iterations, so the bound costs them nothing.
/// </remarks>
public static class TensorRtDefaults
{
    /// <summary>TensorRT EP option that caps the partitioning search.</summary>
    public const string MaxPartitionIterationsKey = "trt_max_partition_iterations";

    /// <summary>
    /// LinML's cap. Measured on an RTX 5070 with a dynamic-int8 all-MiniLM-L6-v2: 5, 20 and 100
    /// all end in 23-29 s (dominated by load), while the ORT default of 1000 runs until killed.
    /// </summary>
    public const string MaxPartitionIterations = "100";

    /// <summary>ORT's (deprecated) environment override; an operator who sets it keeps control.</summary>
    public const string MaxPartitionIterationsEnvVar = "ORT_TENSORRT_MAX_PARTITION_ITERATIONS";

    /// <summary>
    /// Returns the caller's options plus LinML's defaults for keys the caller did not set.
    /// An explicit option always wins, and the ORT environment override suppresses the default.
    /// </summary>
    public static Dictionary<string, string> WithDefaults(
        IReadOnlyDictionary<string, string>? options,
        Func<string, string?>? getEnvironmentVariable = null)
    {
        var merged = options is null
            ? new Dictionary<string, string>(StringComparer.Ordinal)
            : new Dictionary<string, string>(options, StringComparer.Ordinal);
        getEnvironmentVariable ??= Environment.GetEnvironmentVariable;

        if (!merged.ContainsKey(MaxPartitionIterationsKey)
            && string.IsNullOrWhiteSpace(getEnvironmentVariable(MaxPartitionIterationsEnvVar)))
        {
            merged[MaxPartitionIterationsKey] = MaxPartitionIterations;
        }

        return merged;
    }
}
