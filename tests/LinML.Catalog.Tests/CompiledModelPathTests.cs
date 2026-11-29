using LinML.Catalog;
using Xunit;

namespace LinML.Catalog.Tests;

public class CompiledModelPathTests
{
    private static readonly byte[] ModelBytes = [1, 2, 3, 4];

    [Fact]
    public void Path_shares_invalidation_key_with_context_cache()
    {
        string context = EpContextCache.ContextFilePath("/root", "EP", "1.32.0", ModelBytes);
        string compiled = EpContextCache.CompiledModelPath("/root", "EP", "1.32.0", ModelBytes);
        // Same directory and same digest stem as the implicit cache: an ORT upgrade
        // or model change invalidates both mechanisms identically.
        Assert.Equal(Path.GetDirectoryName(context), Path.GetDirectoryName(compiled));
        Assert.EndsWith(".compiled.onnx", compiled);
    }

    [Fact]
    public void Distinct_models_or_eps_produce_distinct_paths()
    {
        string a = EpContextCache.CompiledModelPath("/root", "EP", "1.32.0", ModelBytes);
        string b = EpContextCache.CompiledModelPath("/root", "EP", "1.32.0", [5, 6, 7]);
        string c = EpContextCache.CompiledModelPath("/root", "OTHER", "1.32.0", ModelBytes);
        Assert.NotEqual(a, b);
        Assert.NotEqual(a, c);
    }
}
