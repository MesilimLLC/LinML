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
    public void Plugin_build_changes_the_artifact_path()
    {
        string directory = Path.Combine(Path.GetTempPath(), "linml-plugin-digest-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            string library = Path.Combine(directory, "libtrt-rtx.so");
            File.WriteAllBytes(library, [1, 2, 3]);
            var registered = new Dictionary<string, string> { ["trt-rtx"] = library };
            string stockBuild = EpContextCache.PluginBuildDigest("NvTensorRTRTXExecutionProvider", registered);
            string stockPath = EpContextCache.CompiledModelPath(
                "/root", "NvTensorRTRTXExecutionProvider", "1.32.0", "model", null, stockBuild);

            File.WriteAllBytes(library, [4, 5, 6]);
            string updatedBuild = EpContextCache.PluginBuildDigest("NvTensorRTRTXExecutionProvider", registered);
            string updatedPath = EpContextCache.CompiledModelPath(
                "/root", "NvTensorRTRTXExecutionProvider", "1.32.0", "model", null, updatedBuild);

            Assert.NotEqual(stockBuild, updatedBuild);
            Assert.NotEqual(stockPath, updatedPath);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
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

    [Fact]
    public void Snapshot_preserves_nested_external_data_and_digest()
    {
        var directory = Directory.CreateTempSubdirectory("linml-digest-");
        try
        {
            string source = Directory.CreateDirectory(Path.Combine(directory.FullName, "source")).FullName;
            string destination = Directory.CreateDirectory(Path.Combine(directory.FullName, "snapshot")).FullName;
            string model = Path.Combine(source, "model.onnx");
            string weightsDir = Directory.CreateDirectory(Path.Combine(source, "weights")).FullName;
            string weights = Path.Combine(weightsDir, "model.data");
            string unrelated = Path.Combine(weightsDir, "unrelated.data");

            // Put the nested path across the streaming read boundary.
            using (var stream = File.Create(model))
            {
                stream.Position = (1 << 20) - 4;
                stream.Write("weights/model.data"u8);
            }
            File.WriteAllBytes(weights, [1, 2, 3]);
            string digest = EpContextCache.ModelDigest(model);
            File.WriteAllBytes(unrelated, [8, 9]);
            Assert.Equal(digest, EpContextCache.ModelDigest(model));

            string snapshot = EpContextCache.CopyModelSnapshot(model, destination);
            Assert.Equal(digest, EpContextCache.ModelDigest(snapshot));
            Assert.False(File.Exists(Path.Combine(destination, "weights", "unrelated.data")));

            File.WriteAllBytes(weights, [4, 5, 6]);
            Assert.NotEqual(digest, EpContextCache.ModelDigest(model));
            File.WriteAllText(model, "new source model");
            Assert.Equal(digest, EpContextCache.ModelDigest(snapshot));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }
}
