using LinML.Catalog;
using Xunit;

namespace LinML.Catalog.Tests;

public sealed class EpContextCacheTests
{
    private static byte[] Model(string seed) => System.Text.Encoding.UTF8.GetBytes(seed);

    [Fact]
    public void ContextFilePath_IsDeterministic()
    {
        byte[] model = Model("tiny-conv");
        string a = EpContextCache.ContextFilePath("/cache", "QNNExecutionProvider", "1.31.0", model);
        string b = EpContextCache.ContextFilePath("/cache", "QNNExecutionProvider", "1.31.0", model);
        Assert.Equal(a, b);
    }

    [Fact]
    public void ContextFilePath_ChangesWithModelBytes()
    {
        string a = EpContextCache.ContextFilePath("/cache", "QNNExecutionProvider", "1.31.0", Model("one"));
        string b = EpContextCache.ContextFilePath("/cache", "QNNExecutionProvider", "1.31.0", Model("two"));
        Assert.NotEqual(a, b);
    }

    [Fact]
    public void ContextFilePath_ChangesWithOrtVersion_SoUpgradesInvalidate()
    {
        byte[] model = Model("tiny-conv");
        string a = EpContextCache.ContextFilePath("/cache", "QNNExecutionProvider", "1.31.0", model);
        string b = EpContextCache.ContextFilePath("/cache", "QNNExecutionProvider", "1.32.0", model);
        Assert.NotEqual(a, b);
    }

    [Fact]
    public void ContextFilePath_ChangesWithEp()
    {
        byte[] model = Model("tiny-conv");
        string a = EpContextCache.ContextFilePath("/cache", "QNNExecutionProvider", "1.31.0", model);
        string b = EpContextCache.ContextFilePath("/cache", "NvTensorRTRTXExecutionProvider", "1.31.0", model);
        Assert.NotEqual(a, b);
    }

    [Fact]
    public void ContextFilePath_SanitizesAndNestsUnderRoot()
    {
        string path = EpContextCache.ContextFilePath("/cache", "QNNExecutionProvider", "1.31.0", Model("tiny-conv"));
        Assert.StartsWith(Path.Combine("/cache", "ep-context", "QNNExecutionProvider", "1.31.0"), path);
        Assert.EndsWith(".onnx.bin", path);
        Assert.DoesNotContain("..", Path.GetFileName(path));
    }

    [Fact]
    public void Enable_CreatesDirectoryAndReturnsPath()
    {
        string root = Path.Combine(Path.GetTempPath(), "linml-epctx-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var options = new Microsoft.ML.OnnxRuntime.SessionOptions();
            string path = EpContextCache.Enable(options, root, "QNNExecutionProvider", "1.31.0", Model("tiny-conv"));
            Assert.True(Directory.Exists(Path.GetDirectoryName(path)));
            Assert.Equal(EpContextCache.ContextFilePath(root, "QNNExecutionProvider", "1.31.0", Model("tiny-conv")), path);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, recursive: true);
        }
    }
}
