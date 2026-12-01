using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace LinML.Runtime.Onnx.Tests;

/// <summary>
/// Which cached compiled artifacts <see cref="OnnxSessionFactory"/> is willing to load.
/// Earlier versions cached the output of a <c>compile --allow-partial</c> that compiled
/// nothing; such a file holds no EPContext node, so it is not a compiled artifact. For
/// TensorRT it is not even loadable, and for CPU/CUDA it is a plain copy of the model.
/// </summary>
public sealed class OnnxSessionFactoryArtifactTests : IDisposable
{
    private readonly string _dir = Directory.CreateTempSubdirectory("linml-factory-artifact-test-").FullName;

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static OnnxSessionFactory Factory() => new(NullLogger<OnnxSessionFactory>.Instance);

    private string Write(string name, byte[] bytes)
    {
        string path = Path.Combine(_dir, name);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    [Fact]
    public void UsableArtifact_SkipsArtifactWithoutEpContextNode()
    {
        string stale = Write("stale.compiled.onnx", OnnxCompilerTests.CreateModel("Identity"));

        Assert.Null(Factory().UsableArtifact(stale));
        Assert.True(File.Exists(stale), "ignoring a stale artifact must not delete it");
    }

    [Fact]
    public void UsableArtifact_KeepsArtifactWithEpContextNode()
    {
        string compiled = Write("good.compiled.onnx", OnnxCompilerTests.CreateModel("EPContext"));

        Assert.Equal(compiled, Factory().UsableArtifact(compiled));
    }

    [Fact]
    public void UsableArtifact_LeavesUnparseableArtifactToOrt()
    {
        // Graph field (7) declaring a length far beyond the file: the reader cannot tell
        // what is inside, so ORT gets to decide rather than the artifact being discarded.
        string unreadable = Write("odd.compiled.onnx", [0x3A, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F]);

        Assert.Equal(unreadable, Factory().UsableArtifact(unreadable));
    }
}
