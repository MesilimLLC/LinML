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

    [Fact]
    public void Provider_options_change_the_artifact_path()
    {
        const string digest = "abc123";
        var plain = EpContextCache.CompiledModelPath("/root", "EP", "1.32.0", digest, null);
        var tuned = EpContextCache.CompiledModelPath("/root", "EP", "1.32.0", digest,
            new Dictionary<string, string> { ["device_type"] = "GPU" });
        Assert.NotEqual(plain, tuned);
    }

    [Fact]
    public void Options_digest_is_order_independent()
    {
        var a = new Dictionary<string, string> { ["x"] = "1", ["y"] = "2" };
        var b = new Dictionary<string, string> { ["y"] = "2", ["x"] = "1" };
        Assert.Equal(EpContextCache.OptionsDigest(a), EpContextCache.OptionsDigest(b));
        Assert.Equal(string.Empty, EpContextCache.OptionsDigest(null));
    }

    [Fact]
    public void Model_digest_covers_external_data_siblings()
    {
        string dir = Path.Combine(Path.GetTempPath(), "linml-digest-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(dir);
        try
        {
            string model = Path.Combine(dir, "model.onnx");
            string weights = Path.Combine(dir, "model.onnx_data");
            // The model references its external weights by file name.
            File.WriteAllBytes(model, System.Text.Encoding.UTF8.GetBytes("graph location=model.onnx_data"));
            File.WriteAllBytes(weights, [1, 2, 3]);
            string before = EpContextCache.ModelDigest(model);

            File.WriteAllBytes(weights, [4, 5, 6]);
            string after = EpContextCache.ModelDigest(model);

            Assert.NotEqual(before, after);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}
